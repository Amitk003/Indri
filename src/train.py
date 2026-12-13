"""Training pipeline for INDRI.

Run a full training (3000 iterations, the default) with:

    uv run python -m src.train

Run a short smoke test (20 iterations) with:

    uv run python -m src.train --max_iters 20

How this module reuses the existing components (nothing is rewritten):

  * Importing ``src/dataset.py`` performs workflow steps 1-4 exactly
    as specified: it loads ``data/input.txt`` (raising a clear
    FileNotFoundError if missing), builds the CharacterTokenizer,
    encodes the whole text, and makes the deterministic 90/10
    train/validation split. It also selects the device
    (``dataset.device``: ``cuda:0`` if available, else CPU) and
    provides ``get_batch(split)``.
  * The model (``IndriGPT`` from ``src/model.py``) is built with the
    tokenizer's *actual* vocabulary size, moved to that same device,
    and optimized with AdamW.
  * Each iteration: draw a training batch, forward the inputs,
    compute cross-entropy between the raw logits and the shifted
    targets, zero gradients, backpropagate, and step the optimizer.
  * Periodically (and at the start/end) the average train/validation
    loss is estimated over several batches in eval mode under
    ``torch.no_grad()`` — no computation graph is stored, so
    evaluation is cheap in memory.
  * Checkpoints (model + optimizer state, iteration, model/training
    configuration, and vocabulary info for rebuilding the tokenizer)
    are saved periodically during training and finally to
    ``checkpoints/indri_final.pt``.

FP32 throughout (no mixed precision yet), per the project plan.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

# Sibling modules in src/. Works both as `python -m src.train` and as a
# plain script import, hence the package-style fallback.
try:
    import dataset
    from config import TrainingConfig
    from model import IndriGPT
except ImportError:  # pragma: no cover - fallback for package-style imports
    from src import dataset
    from src.config import TrainingConfig
    from src.model import IndriGPT

# checkpoints/ lives at the project root (next to src/, data/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
FINAL_CHECKPOINT_PATH = CHECKPOINT_DIR / "indri_final.pt"


def calculate_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: nn.Module,
) -> torch.Tensor:
    """Forward a batch and compute its cross-entropy loss.

    Shapes:
        inputs:  (batch_size, sequence_length) token IDs, e.g. (64, 128)
        model output (logits): (batch_size, sequence_length, vocab_size),
            e.g. (64, 128, 65) — one score per possible next character
            at every position.
        targets: (batch_size, sequence_length), e.g. (64, 128) — the
            correct next character ID at every position.

    ``nn.CrossEntropyLoss`` expects 2-D logits ``(N, vocab_size)`` and
    1-D class targets ``(N,)``, where N = every (batch, position) pair
    flattened together. So logits are reshaped (64, 128, 65) ->
    (8192, 65) and targets (64, 128) -> (8192,). The loss is the mean
    negative log-likelihood over all 8192 next-character predictions.

    No softmax is applied first: CrossEntropyLoss already combines
    log-softmax + negative log-likelihood internally and is
    numerically stable that way.
    """
    logits = model(inputs)
    batch_size, sequence_length, vocab_size = logits.shape
    loss = loss_fn(
        logits.view(batch_size * sequence_length, vocab_size),
        targets.view(batch_size * sequence_length),
    )
    return loss


@torch.no_grad()  # evaluation builds no computation graph -> low memory
def estimate_loss(
    model: nn.Module,
    config: TrainingConfig,
    loss_fn: nn.Module,
) -> dict[str, float]:
    """Average train/validation loss over several batches per split.

    Switches the model to eval mode (dropout off, so estimates are
    stable and comparable), averages ``config.eval_iters`` batch
    losses for each split, restores train mode, and returns e.g.
    ``{"train": 1.2345, "val": 1.3456}``.
    """
    model.eval()
    losses: dict[str, float] = {}
    for split in ("train", "val"):
        total_loss = 0.0
        for _ in range(config.eval_iters):
            # Batches come back already on dataset.device (cuda:0/CPU),
            # the same device the model lives on.
            xb, yb = dataset.get_batch(split)
            total_loss += calculate_loss(model, xb, yb, loss_fn).item()
        losses[split] = total_loss / config.eval_iters
    model.train()  # restore training mode (dropout back on) afterwards
    return losses


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    config: TrainingConfig,
    losses: dict[str, float] | None = None,
) -> Path:
    """Save a checkpoint with everything needed to resume/rebuild later.

    Contains the model and optimizer ``state_dict``s (so training can
    be resumed and the trained weights reused), the current iteration,
    the model and training configuration, and the vocabulary
    information (the sorted character list plus stoi/itos maps) needed
    to reconstruct an identical tokenizer for generation.
    """
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
        "model_config": config.model_config_dict(),
        "training_config": {
            "batch_size": config.batch_size,
            "block_size": config.block_size,
            "max_iters": config.max_iters,
            "learning_rate": config.learning_rate,
            "eval_interval": config.eval_interval,
            "eval_iters": config.eval_iters,
            "seed": config.seed,
        },
        # Vocabulary info: `vocab` alone suffices to rebuild the
        # tokenizer (CharacterTokenizer("".join(vocab)) reproduces the
        # same sorted vocabulary); stoi/itos are saved for convenience.
        "vocab": list(dataset.tokenizer.vocab),
        "stoi": dict(dataset.tokenizer.stoi),
        "itos": dict(dataset.tokenizer.itos),
        "losses": losses,
    }
    torch.save(checkpoint, path)
    return path


def train(config: TrainingConfig) -> dict:
    """Run the full training pipeline; return a summary dictionary."""
    config.validate()

    # dataset.py's get_batch() uses ITS batch_size/block_size constants.
    # Fail loudly if this config disagrees, rather than training with
    # silently mismatched sequence lengths.
    if config.batch_size != dataset.batch_size:
        raise ValueError(
            f"config.batch_size ({config.batch_size}) must match "
            f"dataset.batch_size ({dataset.batch_size}) used by "
            f"get_batch(); update both or neither."
        )
    if config.block_size != dataset.block_size:
        raise ValueError(
            f"config.block_size ({config.block_size}) must match "
            f"dataset.block_size ({dataset.block_size}) used by "
            f"get_batch(); update both or neither."
        )

    # Reproducible model initialisation and batch sampling.
    torch.manual_seed(config.seed)

    # Use the tokenizer's ACTUAL vocabulary size (65), not a hard-coded
    # number, and dataset's device (cuda:0 when CUDA is available).
    config.vocab_size = dataset.tokenizer.vocab_size
    device = dataset.device

    model = IndriGPT(**config.model_config_dict()).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.learning_rate,
    )
    loss_fn = nn.CrossEntropyLoss()

    print(f"Device: {device}")
    print(f"Trainable parameters: {model.count_trainable_parameters():,}")
    print(f"Dataset: {len(dataset.data):,} tokens "
          f"(train {len(dataset.train_data):,}, "
          f"val {len(dataset.val_data):,}), "
          f"vocab size {config.vocab_size}")
    print(f"Training for {config.max_iters} iterations "
          f"(batch_size={config.batch_size}, "
          f"block_size={config.block_size}, "
          f"lr={config.learning_rate}) ...")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.time()
    final_losses: dict[str, float] | None = None

    # One loop covering evaluation points and training steps.
    # Iteration 0 and every eval_interval (plus the final iteration)
    # trigger an evaluation; between them we take optimizer steps.
    # With max_iters=3000 and eval_interval=300 this evaluates at
    # 0, 300, 600, ..., 3000 — the usual nanoGPT-style schedule.
    for iteration in range(config.max_iters + 1):
        is_eval_point = (
            iteration == 0
            or iteration == config.max_iters
            or iteration % config.eval_interval == 0
        )

        if is_eval_point:
            final_losses = estimate_loss(model, config, loss_fn)
            print(
                f"Iteration {iteration}/{config.max_iters} | "
                f"Train Loss: {final_losses['train']:.4f} | "
                f"Val Loss: {final_losses['val']:.4f}"
            )
            # Periodic checkpoint at intermediate eval points, so a
            # crash/interruption doesn't lose all training progress.
            if 0 < iteration < config.max_iters:
                periodic_path = (
                    CHECKPOINT_DIR / f"indri_iter_{iteration:04d}.pt"
                )
                save_checkpoint(
                    periodic_path, model, optimizer, iteration, config,
                    losses=final_losses,
                )
                print(f"  Saved periodic checkpoint: {periodic_path}")

        if iteration == config.max_iters:
            break  # final evaluation done; training complete

        # --- One training step -------------------------------------------
        model.train()
        xb, yb = dataset.get_batch("train")  # (64, 128) each, on device
        loss = calculate_loss(model, xb, yb, loss_fn)
        optimizer.zero_grad(set_to_none=True)  # clear previous gradients
        loss.backward()                        # gradients via backprop
        optimizer.step()                       # AdamW parameter update

    elapsed_seconds = time.time() - start_time

    # Final checkpoint, always at the same well-known location.
    save_checkpoint(
        FINAL_CHECKPOINT_PATH, model, optimizer, config.max_iters,
        config, losses=final_losses,
    )

    # --- Final summary -----------------------------------------------------
    print("-" * 60)
    print(f"Training finished in {elapsed_seconds:.1f}s "
          f"({elapsed_seconds / 60:.1f} min)")
    if final_losses is not None:
        print(f"Final Train Loss: {final_losses['train']:.4f}")
        print(f"Final Val Loss:   {final_losses['val']:.4f}")
    print(f"Final checkpoint saved to: {FINAL_CHECKPOINT_PATH}")

    peak_memory_mb: float | None = None
    if torch.cuda.is_available():
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        )
        print(f"Peak GPU memory: {peak_memory_mb:.1f} MB")

    return {
        "device": str(device),
        "trainable_parameters": model.count_trainable_parameters(),
        "iterations": config.max_iters,
        "final_losses": final_losses,
        "elapsed_seconds": elapsed_seconds,
        "peak_gpu_memory_mb": peak_memory_mb,
        "checkpoint_path": str(FINAL_CHECKPOINT_PATH),
    }


def parse_args() -> TrainingConfig:
    """Build the config from defaults, overridden by CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train the INDRI language model."
    )
    parser.add_argument(
        "--max_iters", type=int, default=None,
        help="Training iterations (default: 3000). E.g. 20 for a "
             "short smoke test.",
    )
    parser.add_argument(
        "--eval_interval", type=int, default=None,
        help="Evaluate (and save a periodic checkpoint) every N "
             "iterations (default: 300).",
    )
    parser.add_argument(
        "--eval_iters", type=int, default=None,
        help="Batches averaged per split during evaluation "
             "(default: 50).",
    )
    parser.add_argument(
        "--learning_rate", type=float, default=None,
        help="AdamW learning rate (default: 0.0003).",
    )
    args = parser.parse_args()

    config = TrainingConfig()
    if args.max_iters is not None:
        config.max_iters = args.max_iters
    if args.eval_interval is not None:
        config.eval_interval = args.eval_interval
    if args.eval_iters is not None:
        config.eval_iters = args.eval_iters
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    return config


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
