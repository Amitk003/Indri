"""Training pipeline for INDRI.

Run a full training (3000 iterations, the default) with:

    uv run python -m src.train

Run a short smoke test (20 iterations) with:

    uv run python -m src.train --max_iters 20

Resume training from a checkpoint (weights, optimizer state, RNG
state and iteration are all restored). ``--max_iters`` always means
the TOTAL target iteration; ``--additional_iters`` instead means
"train N more iterations":

    uv run python -m src.train --resume --max_iters 6000
    uv run python -m src.train --resume checkpoints/indri_iter_0300.pt \
        --additional_iters 500

A resumed run never overwrites its source checkpoint: it first makes
a backup copy, and its final checkpoint defaults to the separate
``checkpoints/indri_resumed_final.pt`` (see --output_checkpoint).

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
    targets, zero gradients, backpropagate, clip the global gradient
    norm to config.max_grad_norm (default 1.0), apply the scheduled
    learning rate, and step the optimizer.
    The learning rate follows a deterministic schedule computed from
    the ABSOLUTE iteration and total target (linear warmup over the
    first warmup_fraction of steps, then cosine decay to
    min_learning_rate) — see get_learning_rate(). Because it depends
    only on absolute iteration, resumed runs automatically continue
    at the correct point of the curve.
  * Periodically (and at the start/end) the average train/validation
    loss is estimated over several batches in eval mode under
    ``torch.no_grad()`` — no computation graph is stored, so
    evaluation is cheap in memory.
  * Checkpoints (model + optimizer state, iteration, model/training
    configuration, and vocabulary info for rebuilding the tokenizer)
    are saved periodically during training and finally to
    ``checkpoints/indri_final.pt``. Separately, whenever an evaluation
    achieves a strictly lower validation loss than any before it, the
    best checkpoint is (atomically) rewritten at
    ``checkpoints/indri_best.pt`` (see --best_checkpoint).

FP32 throughout (no mixed precision yet), per the project plan.
"""

import argparse
import math
import shutil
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
# Resumed runs write here by default so the checkpoint they loaded
# from is never overwritten.
RESUMED_FINAL_CHECKPOINT_PATH = CHECKPOINT_DIR / "indri_resumed_final.pt"
# Best-validation checkpoint: rewritten only on strict improvement.
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "indri_best.pt"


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


def _validate_schedule_values(config: TrainingConfig) -> None:
    """Raise ValueError on unusable schedule settings.

    Mirrors the schedule checks in TrainingConfig.validate() so that
    get_learning_rate() is also safe when called standalone (e.g. in
    tests) with a hand-built config.
    """
    if config.learning_rate <= 0:
        raise ValueError(
            f"learning_rate (base LR) must be positive, got "
            f"{config.learning_rate}."
        )
    if config.min_learning_rate <= 0:
        raise ValueError(
            f"min_learning_rate must be positive, got "
            f"{config.min_learning_rate}."
        )
    if config.min_learning_rate > config.learning_rate:
        raise ValueError(
            f"min_learning_rate ({config.min_learning_rate}) must be "
            f"<= learning_rate/base ({config.learning_rate})."
        )
    if not 0.0 <= config.warmup_fraction < 1.0:
        raise ValueError(
            f"warmup_fraction must be in [0.0, 1.0), got "
            f"{config.warmup_fraction}."
        )


def calculate_warmup_iterations(
    total_iterations: int, config: TrainingConfig
) -> int:
    """Number of warmup iterations for a run of `total_iterations`.

    Warmup length = max(1, int(total * warmup_fraction)), capped at
    the total itself — so even a 1- or 2-iteration smoke run gets a
    well-defined (if trivial) schedule instead of a zero/overflow
    warmup. Returns 0 when warmup_fraction is 0 (no warmup phase).
    """
    _validate_schedule_values(config)
    if total_iterations < 0:
        raise ValueError(
            f"total_iterations must be >= 0, got {total_iterations}."
        )
    if total_iterations == 0 or config.warmup_fraction == 0:
        return 0
    return min(
        total_iterations,
        max(1, int(total_iterations * config.warmup_fraction)),
    )


def get_learning_rate(
    iteration: int,
    config: TrainingConfig,
    total_iterations: int | None = None,
) -> float:
    """Learning rate for an absolute training iteration.

    The schedule is a deterministic function of the ABSOLUTE iteration
    and the TOTAL target iteration count — it has no internal state,
    which is exactly why resuming works: iteration 3000 of a
    10000-iteration target always maps to the same LR whether the run
    is fresh, resumed, or uninterrupted.

    Formula (base = config.learning_rate,
    floor = config.min_learning_rate, W = warmup iterations,
    T = total target iterations):

      * Warmup (iteration < W):  lr grows linearly from just above
        the floor toward the base:
            lr = floor + (base - floor) * (iteration + 1) / W
        (the +1 means the first step already moves a little, the
        last warmup step lands exactly on `base`, and the LR never
        dips below the configured minimum at any point.)

      * Cosine decay (W <= iteration < T): with
        progress = (iteration - W) / (T - W)  in [0, 1):
            lr = floor + (base - floor) * 0.5 * (1 + cos(pi * progress))
        At progress=0 this is `base`; the cosine eases slowly at
        first, fastest in the middle, and flattens out near the floor
        at the end — gentle final convergence instead of bouncing
        around the minimum at a constant LR.

      * Final iteration (iteration >= T): lr = floor exactly.

    The result is clamped to [floor, base] to guard against floating
    point dust. Short runs are safe: W is capped at T (see
    calculate_warmup_iterations), and T=0 simply returns the floor.

    Args:
        iteration: Absolute iteration (completed steps so far);
            the LR returned is used for the NEXT optimizer step.
        config: Schedule settings (base LR, floor, warmup fraction).
        total_iterations: Total target iterations. Defaults to
            config.max_iters, which train() sets to the resolved
            total target (including on resumed runs).
    """
    _validate_schedule_values(config)
    if iteration < 0:
        raise ValueError(f"iteration must be >= 0, got {iteration}.")
    if total_iterations is None:
        total_iterations = config.max_iters
    if total_iterations < 0:
        raise ValueError(
            f"total_iterations must be >= 0, got {total_iterations}."
        )

    base_lr = float(config.learning_rate)
    min_lr = float(config.min_learning_rate)

    if total_iterations == 0 or iteration >= total_iterations:
        return min_lr

    warmup_iterations = calculate_warmup_iterations(
        total_iterations, config
    )

    # Phase 1: linear warmup from the floor up to the base LR
    # (never below the configured minimum, even at iteration 0).
    if warmup_iterations > 0 and iteration < warmup_iterations:
        warmup_lr = min_lr + (base_lr - min_lr) * (
            iteration + 1
        ) / warmup_iterations
        return max(min_lr, min(base_lr, warmup_lr))

    # Phase 2: cosine decay from base to floor.
    # (Here total > warmup is guaranteed: iteration >= warmup and
    # iteration < total, so the denominator is >= 1.)
    progress = (iteration - warmup_iterations) / max(
        1, total_iterations - warmup_iterations
    )
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    learning_rate = min_lr + (base_lr - min_lr) * cosine_factor
    return max(min_lr, min(base_lr, learning_rate))


def set_learning_rate(
    optimizer: torch.optim.Optimizer, learning_rate: float
) -> float:
    """Set `lr` on every optimizer param group; return it as a float."""
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    return float(learning_rate)


def clip_gradients(model: nn.Module, max_grad_norm: float) -> float:
    """Clip the global norm of all model gradients in-place.

    Computes the combined L2 norm of every parameter's gradient. If
    it exceeds ``max_grad_norm``, every gradient is scaled down by
    the same factor (max_grad_norm / total_norm) so the combined norm
    becomes exactly ``max_grad_norm`` — direction is preserved, only
    magnitude is capped. This prevents a single bad batch from
    producing an enormous update that destabilizes training.

    IMPORTANT: PyTorch's ``clip_grad_norm_`` returns the total norm
    **before** clipping. That pre-clip value is what this function
    returns (as a float), so callers can log the true gradient size
    and detect whether clipping actually engaged
    (``returned_norm > max_grad_norm``). After this call returns, the
    live gradients' norm is <= max_grad_norm (up to float tolerance).

    Must be called after ``loss.backward()`` and before
    ``optimizer.step()`` — clipping after stepping would be useless,
    since the oversized update would already have been applied.

    Raises:
        ValueError: If ``max_grad_norm`` is not positive and finite.
    """
    if not 0 < max_grad_norm < float("inf"):
        raise ValueError(
            f"max_grad_norm must be positive and finite, got "
            f"{max_grad_norm!r}."
        )
    total_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm
    )
    # clip_grad_norm_ returns a (scalar) tensor; convert for logging.
    return float(total_norm.item()) if torch.is_tensor(total_norm) \
        else float(total_norm)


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


def is_new_best(
    val_loss: float, best_val_loss: float | None
) -> bool:
    """True iff `val_loss` strictly improves on the historical best.

    The first finite validation result always counts as best
    (best_val_loss is None). Equal losses do NOT replace the best —
    the earlier checkpoint is kept — and non-finite losses
    (NaN/inf from a diverged run) never count as improvements.
    """
    if val_loss is None or not math.isfinite(val_loss):
        return False
    return best_val_loss is None or val_loss < best_val_loss


def read_best_from_checkpoint(
    checkpoint: dict,
) -> tuple[float | None, int | None]:
    """Extract (best_val_loss, best_iteration) from a checkpoint.

    Older checkpoints (saved before best-checkpoint support) have no
    such keys: return (None, None) so the next evaluation simply
    establishes a fresh best — the source checkpoint's own losses are
    deliberately NOT treated as a historical best, since it may not
    be the best model. Malformed values are likewise ignored with a
    note rather than crashing the resume.
    """
    best_val_loss = checkpoint.get("best_val_loss")
    best_iteration = checkpoint.get("best_iteration")

    valid_val = (
        isinstance(best_val_loss, (int, float))
        and not isinstance(best_val_loss, bool)
        and math.isfinite(float(best_val_loss))
    )
    valid_iter = (
        isinstance(best_iteration, int)
        and not isinstance(best_iteration, bool)
        and best_iteration >= 0
    )
    if best_val_loss is None and best_iteration is None:
        print(
            "Note: checkpoint has no best-validation metadata "
            "(older version); the historical best starts fresh "
            "from this run's first evaluation."
        )
        return None, None
    if not (valid_val and valid_iter):
        print(
            f"Warning: checkpoint best-validation metadata is "
            f"malformed (best_val_loss={best_val_loss!r}, "
            f"best_iteration={best_iteration!r}); ignoring it and "
            f"starting the best tracker fresh."
        )
        return None, None
    return float(best_val_loss), int(best_iteration)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    config: TrainingConfig,
    losses: dict[str, float] | None = None,
    best_val_loss: float | None = None,
    best_iteration: int | None = None,
) -> Path:
    """Save a checkpoint with everything needed to resume/rebuild later.

    Contains the model and optimizer ``state_dict``s (so training can
    be resumed and the trained weights reused), the current iteration,
    the model and training configuration, and the vocabulary
    information (the sorted character list plus stoi/itos maps) needed
    to reconstruct an identical tokenizer for generation.

    Every save also records this evaluation's train/val losses
    (``losses`` plus flat ``train_loss``/``val_loss`` keys) and the
    historical best-validation state (``best_val_loss`` /
    ``best_iteration``), so ANY checkpoint (periodic, best, or final)
    can seed a resumed run's best tracker correctly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
        "model_config": config.model_config_dict(),
        "training_config": {
            "batch_size": config.batch_size,
            "block_size": config.block_size,
            # max_iters is the TOTAL target iteration count.
            "max_iters": config.max_iters,
            # learning_rate is the schedule's BASE (peak) LR — not the
            # transient scheduled value. On resume, the base is
            # restored from here (see train()); the optimizer state
            # separately records the LR actually in effect.
            "learning_rate": config.learning_rate,
            "min_learning_rate": config.min_learning_rate,
            "warmup_fraction": config.warmup_fraction,
            "warmup_iterations": calculate_warmup_iterations(
                config.max_iters, config
            ),
            "current_learning_rate": (
                optimizer.param_groups[0].get("lr", config.learning_rate)
                if optimizer.param_groups
                else config.learning_rate
            ),
            # Global gradient-norm clipping threshold actually in use.
            "max_grad_norm": config.max_grad_norm,
            "eval_interval": config.eval_interval,
            "eval_iters": config.eval_iters,
            "seed": config.seed,
            "resume_from": config.resume_from,
            "additional_iters": config.additional_iters,
            "best_checkpoint": config.best_checkpoint,
        },
        # RNG states, so a resumed run can reproduce the exact batch
        # sampling / dropout sequence of an uninterrupted run.
        # (Added for resumable training; older checkpoints without
        # this key still load — see load_resume_checkpoint.)
        "rng_state": {
            "cpu": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        },
        # Vocabulary info: `vocab` alone suffices to rebuild the
        # tokenizer (CharacterTokenizer("".join(vocab)) reproduces the
        # same sorted vocabulary); stoi/itos are saved for convenience.
        "vocab": list(dataset.tokenizer.vocab),
        "stoi": dict(dataset.tokenizer.stoi),
        "itos": dict(dataset.tokenizer.itos),
        "losses": losses,
        # Flat copies of this evaluation's losses (generation and
        # tooling can read these without unpacking `losses`).
        "train_loss": losses["train"] if losses else None,
        "val_loss": losses["val"] if losses else None,
        # Historical best-validation state at save time.
        "best_val_loss": best_val_loss,
        "best_iteration": best_iteration,
    }
    # Atomic write: save to a temporary sibling file, then rename over
    # the target. A crash/power loss mid-save therefore cannot corrupt
    # the previous good checkpoint at `path`.
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(checkpoint, tmp_path)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _resolve_path(raw_path: str | Path) -> Path:
    """Resolve a user-supplied checkpoint path to an absolute Path.

    Absolute paths are used as-is. Relative paths are first looked up
    relative to the current working directory (the usual case when
    running from the project root), falling back to the project root
    so `checkpoints/...` also works from elsewhere.
    """
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path.resolve()
    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (PROJECT_ROOT / path).resolve()


def load_resume_checkpoint(path: Path, device: torch.device) -> dict:
    """Load and minimally validate a checkpoint for resuming.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        ValueError: If required keys are missing/invalid — notably a
            missing ``optimizer_state_dict`` or ``iteration`` is a
            hard error: resuming must never silently discard the
            optimizer's learned state or guess where training stopped.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Resume checkpoint not found: {path}. Train first "
            f"(uv run python -m src.train) or pass an existing "
            f"checkpoint with --resume <path>."
        )

    # weights_only=False is required because a full training checkpoint
    # contains Python config dicts etc., not just tensors. Only ever
    # load checkpoints you produced yourself with src/train.py.
    # map_location puts every saved tensor on the target device.
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Checkpoint {path} does not contain a checkpoint dict "
            f"(got {type(checkpoint).__name__})."
        )

    required_keys = (
        "model_state_dict",
        "optimizer_state_dict",
        "iteration",
        "model_config",
        "vocab",
        "stoi",
        "itos",
    )
    missing = [key for key in required_keys if key not in checkpoint]
    if missing:
        raise ValueError(
            f"Checkpoint {path} is missing required key(s): "
            f"{', '.join(missing)}. Found keys: "
            f"{sorted(checkpoint.keys())}. Refusing to resume from "
            f"an incomplete checkpoint (optimizer state and iteration "
            f"are never silently discarded or guessed)."
        )

    iteration = checkpoint["iteration"]
    if isinstance(iteration, bool) or not isinstance(iteration, int):
        raise ValueError(
            f"Checkpoint 'iteration' must be an int (completed steps), "
            f"got {iteration!r}."
        )
    if iteration < 0:
        raise ValueError(
            f"Checkpoint 'iteration' must be >= 0, got {iteration}."
        )

    optimizer_state = checkpoint["optimizer_state_dict"]
    if (
        not isinstance(optimizer_state, dict)
        or not optimizer_state.get("state")
    ):
        raise ValueError(
            f"Checkpoint {path} has an empty/missing optimizer state. "
            f"Refusing to resume with a fresh optimizer, which would "
            f"silently discard the trained AdamW moments."
        )
    return checkpoint


def _validate_resume_compatibility(
    config: TrainingConfig, checkpoint: dict
) -> None:
    """Check the checkpoint matches the requested configuration/tokenizer.

    Shape-defining architecture fields must match the config exactly;
    a dropout difference only warns (dropout owns no parameters, so
    resuming with a different dropout is safe). The saved vocabulary
    mappings must exactly equal the live dataset tokenizer's — old
    weights under a different character mapping would be meaningless.
    """
    saved_model_config = checkpoint.get("model_config") or {}
    desired_model_config = config.model_config_dict()

    shape_fields = (
        "vocab_size",
        "embedding_dim",
        "block_size",
        "num_heads",
        "num_layers",
    )
    mismatches = [
        f"{field}: config={desired_model_config.get(field)!r} "
        f"checkpoint={saved_model_config.get(field)!r}"
        for field in shape_fields
        if desired_model_config.get(field) != saved_model_config.get(field)
    ]
    if mismatches:
        raise ValueError(
            "Checkpoint architecture is incompatible with the "
            "requested configuration — refusing to resume:\n  "
            + "\n  ".join(mismatches)
            + "\nResume with the original architecture or start a "
            "fresh training run."
        )

    if desired_model_config.get("dropout") != saved_model_config.get("dropout"):
        print(
            f"Warning: dropout differs (config="
            f"{desired_model_config.get('dropout')}, checkpoint="
            f"{saved_model_config.get('dropout')}); continuing with "
            f"the config value (dropout owns no parameters)."
        )

    if list(checkpoint["vocab"]) != list(dataset.tokenizer.vocab):
        raise ValueError(
            "Checkpoint vocabulary does not match the dataset "
            "tokenizer's vocabulary — refusing to resume under a "
            "different character mapping."
        )
    if checkpoint["stoi"] != dataset.tokenizer.stoi:
        raise ValueError(
            "Checkpoint stoi mapping does not match the dataset "
            "tokenizer's stoi — refusing to resume under a different "
            "character-to-ID mapping."
        )
    if checkpoint["itos"] != dataset.tokenizer.itos:
        raise ValueError(
            "Checkpoint itos mapping does not match the dataset "
            "tokenizer's itos — refusing to resume under a different "
            "ID-to-character mapping."
        )


def _backup_checkpoint(source_path: Path, iteration: int) -> Path:
    """Copy a resume source checkpoint to a backup file (once).

    The backup is `<stem>_backup_iter<iteration>.pt` next to the
    source. An existing backup is never overwritten.
    """
    backup_path = source_path.with_name(
        f"{source_path.stem}_backup_iter{iteration}.pt"
    )
    if backup_path.exists():
        print(f"Checkpoint backup already exists, keeping it: {backup_path}")
        return backup_path
    shutil.copy2(source_path, backup_path)
    print(f"Backed up resume checkpoint to: {backup_path}")
    return backup_path


def _restore_rng_state(checkpoint: dict) -> None:
    """Restore RNG states saved by save_checkpoint, if present.

    Older checkpoints (saved before RNG-state support) simply restart
    sampling from config.seed — training continues correctly, just not
    bit-identical to an uninterrupted run.
    """
    rng_state = checkpoint.get("rng_state")
    if not rng_state:
        print(
            "Note: checkpoint has no RNG state (saved by an older "
            "version); batch sampling restarts from the configured seed."
        )
        return
    try:
        if rng_state.get("cpu") is not None:
            # The checkpoint was loaded with map_location=device, which
            # also moved this CPU ByteTensor onto the GPU — the CPU RNG
            # requires it back on the CPU.
            cpu_state = rng_state["cpu"]
            if torch.is_tensor(cpu_state):
                cpu_state = cpu_state.cpu()
            torch.set_rng_state(cpu_state)
        if rng_state.get("cuda") is not None and torch.cuda.is_available():
            # Same map_location subtlety: CUDA RNG states are CPU
            # ByteTensors too (PyTorch copies them to the device).
            cuda_states = [
                state.cpu() if torch.is_tensor(state) else state
                for state in rng_state["cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Could not restore RNG state from checkpoint: {error}"
        ) from error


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
    # (On resume, saved RNG state — if present — is restored after the
    # model is built, superseding this seed for exact continuation.)
    torch.manual_seed(config.seed)

    # Use the tokenizer's ACTUAL vocabulary size (65), not a hard-coded
    # number, and dataset's device (cuda:0 when CUDA is available).
    config.vocab_size = dataset.tokenizer.vocab_size
    device = dataset.device

    # --- Resolve resume source / output checkpoint paths --------------------
    # Fresh runs keep the historical default (indri_final.pt). Resumed
    # runs default to a SEPARATE output file so the checkpoint being
    # resumed from is never overwritten.
    resume_path: Path | None = None
    checkpoint: dict | None = None
    start_iteration = 0

    if config.output_checkpoint:
        output_checkpoint_path = _resolve_path(config.output_checkpoint)
    elif config.resume_from:
        output_checkpoint_path = RESUMED_FINAL_CHECKPOINT_PATH
    else:
        output_checkpoint_path = FINAL_CHECKPOINT_PATH

    # Best-validation checkpoint output (separate from the final
    # output, so the final save can never clobber the best model).
    best_checkpoint_path = (
        _resolve_path(config.best_checkpoint)
        if config.best_checkpoint
        else BEST_CHECKPOINT_PATH
    )
    if best_checkpoint_path.resolve() == output_checkpoint_path.resolve():
        raise ValueError(
            f"Best checkpoint ({best_checkpoint_path}) is the same file "
            f"as the final output checkpoint "
            f"({output_checkpoint_path}). Choose a different "
            f"--best_checkpoint so the best model is not overwritten "
            f"by the final save."
        )

    # Historical best-validation tracker. Fresh runs start empty; a
    # resumed run seeds it from the source checkpoint's saved
    # best_val_loss/best_iteration when available (see below) — never
    # by assuming the source checkpoint is itself the best model.
    best_val_loss: float | None = None
    best_iteration: int | None = None

    if config.resume_from:
        resume_path = _resolve_path(config.resume_from)
        if output_checkpoint_path.resolve() == resume_path.resolve():
            raise ValueError(
                f"Output checkpoint ({output_checkpoint_path}) is the "
                f"same file as the resume source ({resume_path}). "
                f"Refusing to overwrite the checkpoint being resumed "
                f"from — choose a different --output_checkpoint."
            )

        # Load + validate BEFORE building/training anything.
        checkpoint = load_resume_checkpoint(resume_path, device)
        _validate_resume_compatibility(config, checkpoint)
        start_iteration = checkpoint["iteration"]
        # Preserve the historical best (if the checkpoint carries one):
        # it is only replaced by a strictly lower future val loss.
        best_val_loss, best_iteration = read_best_from_checkpoint(
            checkpoint
        )
        if best_val_loss is not None:
            print(
                f"Historical best val loss: {best_val_loss:.4f} "
                f"at iteration {best_iteration} (from checkpoint)"
            )

        # max_iters is ALWAYS the total target iteration. With
        # --additional_iters, the target is start + additional instead.
        if config.additional_iters is not None:
            target_iteration = start_iteration + config.additional_iters
        else:
            target_iteration = config.max_iters
        if target_iteration <= start_iteration:
            raise ValueError(
                f"Target iteration ({target_iteration}) must exceed the "
                f"resumed iteration ({start_iteration}). Pass a larger "
                f"--max_iters {start_iteration + 1}+ or "
                f"--additional_iters N (N >= 1)."
            )
        # From here on, max_iters means the total target again, so
        # saved checkpoints record the true total they trained to.
        config.max_iters = target_iteration

        # Protect the source on disk before any training/saving happens.
        _backup_checkpoint(resume_path, start_iteration)

    target_iteration = config.max_iters

    model = IndriGPT(**config.model_config_dict()).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.learning_rate,
    )
    loss_fn = nn.CrossEntropyLoss()

    # --- Restore trained state when resuming --------------------------------
    if checkpoint is not None:
        try:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"Checkpoint model weights are incompatible with the "
                f"requested architecture: {error}"
            ) from error

        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (RuntimeError, ValueError, TypeError, KeyError) as error:
            raise ValueError(
                f"Could not restore optimizer state from checkpoint "
                f"{resume_path}: {error}. Refusing to continue with a "
                f"fresh optimizer."
            ) from error

        # Determine the schedule's BASE learning rate. The optimizer
        # state we just restored also carries the LR that was in effect
        # when the checkpoint was saved — under the schedule that is a
        # transient value (e.g. the floor at the end of a finished
        # cosine), NOT the base, so it must not become the new base.
        # The base is restored from training_config["learning_rate"]
        # (saved by save_checkpoint as the base), unless the user
        # explicitly passed --learning_rate. The actual LR used for
        # each step is then computed from the absolute iteration by
        # get_learning_rate() inside the loop and written into the
        # optimizer param groups there — the restored optimizer
        # moments/state themselves are left completely untouched.
        saved_base_lr = (checkpoint.get("training_config") or {}).get(
            "learning_rate"
        )
        if config.learning_rate_explicit:
            print(
                f"Base learning rate overridden to "
                f"{config.learning_rate} (checkpoint base was "
                f"{saved_base_lr}); schedule position still comes "
                f"from the absolute iteration."
            )
        elif saved_base_lr is not None:
            config.learning_rate = float(saved_base_lr)
            print(
                f"Base learning rate preserved from checkpoint: "
                f"{saved_base_lr}"
            )
        else:
            print(
                f"Checkpoint has no saved base learning rate; using "
                f"config base LR {config.learning_rate}."
            )

        # RNG restoration is deferred until after the resume-point
        # evaluation inside the loop (see there): the saved RNG state
        # captures the moment right after the original run's evaluation
        # at this iteration, which is exactly where an uninterrupted
        # run would continue stepping from.

        print(
            f"Resuming from iteration {start_iteration} "
            f"(checkpoint: {resume_path}) -> target {target_iteration} "
            f"({target_iteration - start_iteration} additional iterations)"
        )

    print(f"Device: {device}")
    print(f"Trainable parameters: {model.count_trainable_parameters():,}")
    print(f"Dataset: {len(dataset.data):,} tokens "
          f"(train {len(dataset.train_data):,}, "
          f"val {len(dataset.val_data):,}), "
          f"vocab size {config.vocab_size}")
    print(f"Training from iteration {start_iteration} to "
          f"{target_iteration} "
          f"({target_iteration - start_iteration} iterations, "
          f"batch_size={config.batch_size}, "
          f"block_size={config.block_size}, "
          f"base_lr={config.learning_rate}, "
          f"max_grad_norm={config.max_grad_norm}) ...")
    print(f"LR schedule: linear warmup "
          f"{calculate_warmup_iterations(target_iteration, config)} "
          f"iterations ({config.warmup_fraction:.0%} of target) to "
          f"{config.learning_rate}, then cosine decay to "
          f"{config.min_learning_rate} at iteration {target_iteration}; "
          f"LR at start iteration = "
          f"{get_learning_rate(start_iteration, config, target_iteration):.6f}")
    print(f"Best checkpoint will be saved to: {best_checkpoint_path} "
          f"(only on strict val-loss improvement)")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.time()
    final_losses: dict[str, float] | None = None
    # Gradient-clipping statistics for the CURRENT eval interval:
    # sum of pre-clip total norms, number of steps, and how many of
    # those steps actually needed clipping. Reset after each print.
    grad_norm_sum = 0.0
    grad_norm_steps = 0
    grad_clipped_steps = 0
    # Snapshot of the most recently completed interval (for the
    # returned summary; the live counters reset at every eval print).
    last_interval_grad_norm_avg: float | None = None
    last_interval_grad_steps = 0
    last_interval_clipped_steps = 0
    # True while a resumed run still owes an RNG-state restore (done
    # after the first, resume-point evaluation; see loop below).
    rng_restore_pending = checkpoint is not None

    # One loop covering evaluation points and training steps.
    # The start iteration (0 fresh, or the resumed iteration), every
    # eval_interval, and the final iteration trigger an evaluation;
    # between them we take optimizer steps. With max_iters=3000 and
    # eval_interval=300 a fresh run evaluates at
    # 0, 300, 600, ..., 3000 — the usual nanoGPT-style schedule.
    # Iteration numbering is absolute, so a resumed run continues the
    # original numbering (and evaluation cadence) instead of restarting.
    for iteration in range(start_iteration, target_iteration + 1):
        is_eval_point = (
            iteration == start_iteration
            or iteration == target_iteration
            or iteration % config.eval_interval == 0
        )

        if is_eval_point:
            final_losses = estimate_loss(model, config, loss_fn)
            # LR scheduled for this absolute iteration (at the final
            # iteration this is exactly the minimum LR).
            current_lr = get_learning_rate(
                iteration, config, target_iteration
            )
            # Gradient-norm summary for the interval since the last
            # evaluation: average PRE-clip norm + how often clipping
            # engaged. (At the start iteration no steps have run yet.)
            if grad_norm_steps > 0:
                grad_info = (
                    f"{grad_norm_sum / grad_norm_steps:.4f} "
                    f"(clipped {grad_clipped_steps}/{grad_norm_steps})"
                )
            else:
                grad_info = "n/a (no steps yet)"
            print(
                f"Iteration {iteration}/{target_iteration} | "
                f"LR: {current_lr:.6f} | "
                f"GradNorm(avg): {grad_info} | "
                f"Train Loss: {final_losses['train']:.4f} | "
                f"Val Loss: {final_losses['val']:.4f}"
            )
            # Snapshot this interval for the summary, then start a
            # fresh interval for the next evaluation print.
            if grad_norm_steps > 0:
                last_interval_grad_norm_avg = (
                    grad_norm_sum / grad_norm_steps
                )
                last_interval_grad_steps = grad_norm_steps
                last_interval_clipped_steps = grad_clipped_steps
            grad_norm_sum = 0.0
            grad_norm_steps = 0
            grad_clipped_steps = 0
            # Best-validation checkpoint: only a STRICT improvement
            # replaces it (equal losses keep the earlier model). The
            # save uses the same atomic save_checkpoint as every other
            # checkpoint, and records the new best value/iteration so
            # any later checkpoint can seed a resumed run's tracker.
            if is_new_best(final_losses["val"], best_val_loss):
                best_val_loss = final_losses["val"]
                best_iteration = iteration
                save_checkpoint(
                    best_checkpoint_path, model, optimizer, iteration,
                    config, losses=final_losses,
                    best_val_loss=best_val_loss,
                    best_iteration=best_iteration,
                )
                print(
                    f"  New best checkpoint saved: "
                    f"{best_checkpoint_path} (iteration {iteration}, "
                    f"val loss {best_val_loss:.4f})"
                )
            # Periodic checkpoint at intermediate eval points, so a
            # crash/interruption doesn't lose all training progress.
            # strictly after the start iteration: on a resumed run the
            # start iteration's checkpoint IS the source file, which
            # must never be overwritten. Periodic files live next to
            # this run's final output checkpoint.
            if start_iteration < iteration < target_iteration:
                periodic_path = (
                    output_checkpoint_path.parent
                    / f"indri_iter_{iteration:04d}.pt"
                )
                save_checkpoint(
                    periodic_path, model, optimizer, iteration, config,
                    losses=final_losses,
                    best_val_loss=best_val_loss,
                    best_iteration=best_iteration,
                )
                print(f"  Saved periodic checkpoint: {periodic_path}")

            # On the first (resume-point) evaluation only: rewind the
            # RNG to the checkpoint's saved state now that the baseline
            # evaluation has been printed, so subsequent batch sampling
            # and dropout draws match an uninterrupted run exactly.
            if rng_restore_pending and iteration == start_iteration:
                assert checkpoint is not None  # for type checkers/readers
                _restore_rng_state(checkpoint)
                rng_restore_pending = False

        if iteration == target_iteration:
            break  # final evaluation done; training complete

        # --- One training step -------------------------------------------
        model.train()
        xb, yb = dataset.get_batch("train")  # (64, 128) each, on device
        loss = calculate_loss(model, xb, yb, loss_fn)
        optimizer.zero_grad(set_to_none=True)  # clear previous gradients
        loss.backward()                        # gradients via backprop
        # Global gradient-norm clipping: cap the combined gradient
        # magnitude BEFORE the optimizer applies it. The returned
        # norm is the PRE-clip total norm — used for interval logging
        # and to detect whether clipping engaged on this step.
        total_grad_norm = clip_gradients(model, config.max_grad_norm)
        grad_norm_sum += total_grad_norm
        grad_norm_steps += 1
        if total_grad_norm > config.max_grad_norm:
            grad_clipped_steps += 1
        # Apply the scheduled LR for this ABSOLUTE iteration before
        # stepping. On a resumed run this overwrites only the "lr"
        # param-group value restored from the checkpoint — the AdamW
        # moment state itself is preserved untouched.
        set_learning_rate(
            optimizer, get_learning_rate(iteration, config, target_iteration)
        )
        optimizer.step()                       # AdamW parameter update

    elapsed_seconds = time.time() - start_time

    # Final checkpoint. Fresh runs: checkpoints/indri_final.pt (the
    # historical location). Resumed runs: the separate output path
    # resolved above, so the resume source is never overwritten.
    save_checkpoint(
        output_checkpoint_path, model, optimizer, target_iteration,
        config, losses=final_losses,
        best_val_loss=best_val_loss,
        best_iteration=best_iteration,
    )

    # --- Final summary -----------------------------------------------------
    print("-" * 60)
    print(f"Training finished in {elapsed_seconds:.1f}s "
          f"({elapsed_seconds / 60:.1f} min)")
    if final_losses is not None:
        print(f"Final Train Loss: {final_losses['train']:.4f}")
        print(f"Final Val Loss:   {final_losses['val']:.4f}")
    print(f"Final checkpoint saved to: {output_checkpoint_path}")
    if best_val_loss is not None:
        print(f"Best Val Loss:    {best_val_loss:.4f} "
              f"(at iteration {best_iteration})")
    else:
        print("Best Val Loss:    n/a (no finite validation loss seen)")
    print(f"Best checkpoint:  {best_checkpoint_path}")

    peak_memory_mb: float | None = None
    if torch.cuda.is_available():
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        )
        print(f"Peak GPU memory: {peak_memory_mb:.1f} MB")

    return {
        "device": str(device),
        "trainable_parameters": model.count_trainable_parameters(),
        "iterations": target_iteration,
        "start_iteration": start_iteration,
        "target_iteration": target_iteration,
        "additional_iterations": target_iteration - start_iteration,
        "resume_from": str(resume_path) if resume_path else None,
        "base_learning_rate": config.learning_rate,
        "min_learning_rate": config.min_learning_rate,
        "warmup_fraction": config.warmup_fraction,
        "warmup_iterations": calculate_warmup_iterations(
            target_iteration, config
        ),
        "final_learning_rate": get_learning_rate(
            target_iteration, config, target_iteration
        ),
        "max_grad_norm": config.max_grad_norm,
        "last_interval_grad_norm_avg": last_interval_grad_norm_avg,
        "last_interval_grad_steps": last_interval_grad_steps,
        "last_interval_clipped_steps": last_interval_clipped_steps,
        "best_val_loss": best_val_loss,
        "best_iteration": best_iteration,
        "best_checkpoint_path": str(best_checkpoint_path),
        "final_losses": final_losses,
        "elapsed_seconds": elapsed_seconds,
        "peak_gpu_memory_mb": peak_memory_mb,
        "checkpoint_path": str(output_checkpoint_path),
    }


def parse_args() -> TrainingConfig:
    """Build the config from defaults, overridden by CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train the INDRI language model."
    )
    # --max_iters (TOTAL target) and --additional_iters (extra steps
    # when resuming) are alternative ways to say where training ends;
    # allowing both at once would be ambiguous, hence mutually exclusive.
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--max_iters", type=int, default=None,
        help="TOTAL target iteration (default: 3000). For fresh runs "
             "this is also the number of steps; when resuming it is "
             "the absolute iteration to train until, e.g. "
             "--resume --max_iters 6000 continues a 3000-iteration "
             "checkpoint for 3000 more steps.",
    )
    target_group.add_argument(
        "--additional_iters", type=int, default=None,
        help="Resume-only: train this many MORE iterations beyond "
             "the checkpoint's iteration (target = checkpoint "
             "iteration + N). Mutually exclusive with --max_iters.",
    )
    parser.add_argument(
        "--resume", type=str, nargs="?", const=str(FINAL_CHECKPOINT_PATH),
        default=None, metavar="PATH",
        help="Resume training from a checkpoint, restoring model "
             "weights, optimizer state, RNG state and iteration. "
             "PATH is optional and defaults to "
             "checkpoints/indri_final.pt. Without --resume, training "
             "always starts fresh from random initialization.",
    )
    parser.add_argument(
        "--output_checkpoint", type=str, default=None, metavar="PATH",
        help="Final checkpoint output path. Defaults: "
             "checkpoints/indri_final.pt (fresh) or "
             "checkpoints/indri_resumed_final.pt (resumed), so a "
             "resumed run never overwrites its source checkpoint.",
    )
    parser.add_argument(
        "--best_checkpoint", type=str, default=None, metavar="PATH",
        help="Best-validation checkpoint output path (default: "
             "checkpoints/indri_best.pt). Rewritten only when an "
             "evaluation achieves a strictly lower validation loss. "
             "Must differ from the final output checkpoint.",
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
        help="AdamW BASE (peak) learning rate for the warmup -> "
             "cosine schedule (default: 0.0003). On resume, the "
             "checkpoint's base learning rate is preserved unless "
             "this flag is given explicitly.",
    )
    parser.add_argument(
        "--min_learning_rate", type=float, default=None,
        help="Cosine-decay floor learning rate (default: 0.00003, "
             "must be <= the base learning rate).",
    )
    parser.add_argument(
        "--warmup_fraction", type=float, default=None,
        help="Fraction of the total target iterations used for "
             "linear warmup (default: 0.05). Must be in [0, 1).",
    )
    parser.add_argument(
        "--max_grad_norm", type=float, default=None,
        help="Global gradient-norm clipping threshold (default: "
             "1.0). Gradients are scaled down proportionally "
             "whenever their combined norm exceeds this value.",
    )
    args = parser.parse_args()

    config = TrainingConfig()
    if args.max_iters is not None:
        config.max_iters = args.max_iters
    if args.additional_iters is not None:
        config.additional_iters = args.additional_iters
    if args.resume is not None:
        config.resume_from = args.resume
    if args.output_checkpoint is not None:
        config.output_checkpoint = args.output_checkpoint
    if args.best_checkpoint is not None:
        config.best_checkpoint = args.best_checkpoint
    if args.eval_interval is not None:
        config.eval_interval = args.eval_interval
    if args.eval_iters is not None:
        config.eval_iters = args.eval_iters
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
        # Remember this was explicit: on resume it overrides the BASE
        # learning rate stored in the checkpoint's training_config.
        config.learning_rate_explicit = True
    if args.min_learning_rate is not None:
        config.min_learning_rate = args.min_learning_rate
    if args.warmup_fraction is not None:
        config.warmup_fraction = args.warmup_fraction
    if args.max_grad_norm is not None:
        config.max_grad_norm = args.max_grad_norm
    return config


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
