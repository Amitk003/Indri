"""Text generation for INDRI from a trained checkpoint.

Loads ``checkpoints/indri_final.pt`` (saved by ``src/train.py``),
rebuilds the model and tokenizer *exactly* as they were during
training, and generates new Shakespeare-style text one character at a
time (autoregressive sampling):

    prompt -> encode -> model -> last-position logits
           -> divide by temperature -> softmax -> sample next char
           -> append -> repeat

Usage (from the project root):

    uv run python -m src.generate
    uv run python -m src.generate --prompt "ROMEO:" --max_new_tokens 500
    uv run python -m src.generate --prompt "To be or not" \
        --max_new_tokens 300 --temperature 0.8
    uv run python -m src.generate --checkpoint checkpoints/indri_final.pt

The generated text (prompt + continuation) is printed and also saved
to ``outputs/generated.txt``.

Temperature controls how adventurous sampling is, by dividing the
logits before softmax:

  * Lower temperature (< 1.0, e.g. 0.5): logit gaps grow, the
    probability distribution sharpens toward the model's favourite
    characters — more conservative, predictable, repetitive text.
  * Temperature = 1.0: samples from the model's raw probabilities.
  * Higher temperature (> 1.0, e.g. 1.2): logit gaps shrink, the
    distribution flattens — more varied, unpredictable, sometimes
    incoherent text.

Temperature must be positive; 0 or negative values raise ValueError.
"""

import argparse
from pathlib import Path

import torch

# Sibling modules in src/ (package-style fallback for `python -m src.generate`).
try:
    from model import IndriGPT
    from tokenizer import CharacterTokenizer
except ImportError:  # pragma: no cover - fallback for package-style imports
    from src.model import IndriGPT
    from src.tokenizer import CharacterTokenizer

# Paths relative to the project root (parent of src/), so the script
# works from any current directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "indri_final.pt"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "generated.txt"


def reconstruct_tokenizer(checkpoint: dict) -> CharacterTokenizer:
    """Rebuild the tokenizer with EXACTLY the training-time mapping.

    ``src/train.py`` saves ``vocab`` (the sorted character list) plus
    ``stoi``/``itos`` in every checkpoint. ``CharacterTokenizer``
    derives its mapping as ``sorted(set(text))``, so feeding it the
    saved characters reproduces the identical mapping — provided the
    saved vocabulary is the sorted, duplicate-free list training used.

    Because a mismatched mapping would silently make the trained
    weights produce garbage, the reconstruction is verified against
    the saved ``stoi``/``itos`` and a clear error is raised on any
    mismatch.
    """
    vocab = checkpoint.get("vocab")
    if not vocab:
        raise ValueError(
            "Checkpoint does not contain 'vocab' (the saved character "
            "list) — cannot reconstruct the tokenizer exactly as "
            "trained. Re-save the checkpoint with src/train.py."
        )
    if any(not isinstance(ch, str) or len(ch) != 1 for ch in vocab):
        raise ValueError(
            f"Checkpoint 'vocab' must be a list of single characters, "
            f"got: {vocab!r}"
        )
    if len(set(vocab)) != len(vocab):
        raise ValueError(
            f"Checkpoint 'vocab' contains duplicate characters: {vocab!r}"
        )

    # CharacterTokenizer sorts the unique characters, so joining the
    # (already sorted) saved vocabulary reproduces the training maps.
    tokenizer = CharacterTokenizer("".join(vocab))

    # Verify the reconstruction against what was actually saved.
    saved_stoi = checkpoint.get("stoi")
    if saved_stoi is not None and tokenizer.stoi != saved_stoi:
        raise ValueError(
            "Reconstructed tokenizer's stoi does not match the "
            "checkpoint's stoi — the saved vocabulary does not "
            "reproduce the training-time character-to-ID mapping. "
            "Refusing to generate with a mismatched tokenizer."
        )
    saved_itos = checkpoint.get("itos")
    if saved_itos is not None and tokenizer.itos != saved_itos:
        raise ValueError(
            "Reconstructed tokenizer's itos does not match the "
            "checkpoint's itos — refusing to generate with a "
            "mismatched tokenizer."
        )
    return tokenizer


def load_model_and_tokenizer(
    checkpoint_path: Path, device: torch.device
) -> tuple[IndriGPT, CharacterTokenizer, dict]:
    """Load a trained model + tokenizer from a checkpoint.

    Steps: verify the file exists, load it (mapping tensors straight
    to ``device``), rebuild the tokenizer from the saved vocabulary,
    rebuild ``IndriGPT`` from the saved ``model_config``, load the
    trained ``model_state_dict`` into it (strictly — any architecture
    mismatch raises instead of silently using random weights), move
    to ``device``, and switch to eval mode (dropout off).

    Returns:
        ``(model, tokenizer, checkpoint_dict)``.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model "
            f"first (uv run python -m src.train) or pass a different "
            f"path with --checkpoint."
        )

    # weights_only=False is required because a full training checkpoint
    # contains Python config dicts etc., not just tensors. Only ever
    # load checkpoints you produced yourself with src/train.py.
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )

    for key in ("model_state_dict", "model_config"):
        if key not in checkpoint:
            raise ValueError(
                f"Checkpoint {checkpoint_path} is missing required key "
                f"{key!r} (found keys: {sorted(checkpoint.keys())})."
            )

    tokenizer = reconstruct_tokenizer(checkpoint)

    # Rebuild the model with exactly the architecture it was trained with.
    model_config = dict(checkpoint["model_config"])
    model = IndriGPT(**model_config)

    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary size ({tokenizer.vocab_size}) does "
            f"not match the model_config vocab_size "
            f"({model.vocab_size}) in the checkpoint."
        )

    # Load the TRAINED weights (strict=True verifies every key/shape).
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()  # dropout off: generation must be pure sampling, not training
    return model, tokenizer, checkpoint


def generate(
    model: IndriGPT,
    tokenizer: CharacterTokenizer,
    prompt: str,
    max_new_tokens: int = 500,
    temperature: float = 0.8,
) -> str:
    """Generate text autoregressively from a prompt.

    Args:
        model: Trained ``IndriGPT`` (eval mode is enforced here).
        tokenizer: The tokenizer reconstructed from training.
        prompt: Starting text, e.g. ``"ROMEO:"``. Characters outside
            the training vocabulary raise the tokenizer's ValueError.
            An empty prompt is seeded with a single newline token
            (an in-vocabulary character) so generation has a first
            position to condition on; the returned text then starts
            with that seed character.
        max_new_tokens: How many NEW characters to sample after the
            prompt (0 returns the prompt/seed unchanged).
        temperature: Sampling temperature, must be > 0. Lower values
            sharpen the distribution (conservative, predictable text);
            higher values flatten it (varied, unpredictable text).

    Returns:
        The full text: prompt (or seed character) + generated
        continuation, decoded back to a string. For a non-empty
        prompt, ``len(result) == len(prompt) + max_new_tokens``.
    """
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be a string, got {type(prompt).__name__}.")
    if max_new_tokens < 0:
        raise ValueError(
            f"max_new_tokens must be >= 0, got {max_new_tokens}."
        )
    if temperature <= 0:
        raise ValueError(
            f"temperature must be positive, got {temperature}. "
            f"(Lower = more conservative/predictable, "
            f"higher = more varied/unpredictable.)"
        )

    # Run on whatever device the model lives on (cuda:0 or CPU) and
    # never build a computation graph during generation.
    device = next(model.parameters()).device
    model.eval()

    # Encode the prompt. Empty prompt: seed with '\n' (in the trained
    # vocabulary; if a future vocab lacked it, fall back to vocab[0]).
    if prompt:
        token_ids = tokenizer.encode(prompt)
    else:
        seed_char = "\n" if "\n" in tokenizer.stoi else tokenizer.vocab[0]
        token_ids = [tokenizer.stoi[seed_char]]

    # Shape (1, T): a batch of one sequence.
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop context to the most recent block_size tokens — the
            # model supports at most that many positions. Early on the
            # sequence is shorter than block_size and is used as-is.
            context = input_ids[:, -model.block_size:]

            # (1, T, vocab_size) -> last position only -> (vocab_size,)
            logits = model(context)
            next_token_logits = logits[0, -1, :]

            # Temperature scaling BEFORE softmax: dividing by T<1
            # sharpens the distribution; T>1 flattens it.
            probabilities = torch.softmax(
                next_token_logits / temperature, dim=-1
            )

            # Sample (not argmax) one token ID from the distribution.
            # multinomial on a 1-D probability vector returns shape (1,);
            # unsqueeze(0) makes it (1, 1): one row, one sampled token.
            next_id = torch.multinomial(
                probabilities, num_samples=1
            ).unsqueeze(0)

            # Append the sampled token: (1, T) -> (1, T+1).
            input_ids = torch.cat([input_ids, next_id], dim=1)

    # Decode the whole sequence back to text on CPU (tolist() moves it).
    return tokenizer.decode(input_ids[0].tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Shakespeare-style text with trained INDRI."
    )
    parser.add_argument(
        "--prompt", type=str, default="ROMEO:",
        help='Starting text for generation (default: "ROMEO:").',
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=500,
        help="Number of NEW characters to generate after the prompt "
             "(default: 500).",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.8,
        help="Sampling temperature > 0 (default: 0.8). Lower = more "
             "conservative/predictable; higher = more varied/"
             "unpredictable.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to a trained checkpoint .pt file "
             "(default: checkpoints/indri_final.pt).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Fail fast on an invalid temperature before loading anything.
    if args.temperature <= 0:
        raise ValueError(
            f"temperature must be positive, got {args.temperature}. "
            f"(Lower = more conservative/predictable, "
            f"higher = more varied/unpredictable.)"
        )
    if args.max_new_tokens < 0:
        raise ValueError(
            f"max_new_tokens must be >= 0, got {args.max_new_tokens}."
        )

    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else DEFAULT_CHECKPOINT_PATH
    )
    if not checkpoint_path.is_absolute():
        checkpoint_path = (PROJECT_ROOT / checkpoint_path).resolve() \
            if not checkpoint_path.exists() else checkpoint_path.resolve()

    # Same device convention as dataset.py: first CUDA GPU if present.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model, tokenizer, checkpoint = load_model_and_tokenizer(
        checkpoint_path, device
    )

    print(f"Device: {device}")
    print(f"Checkpoint loaded: {checkpoint_path}")
    if "iteration" in checkpoint:
        iteration = checkpoint["iteration"]
        losses = checkpoint.get("losses") or {}
        loss_note = ""
        if losses:
            loss_note = (f", train loss {losses.get('train', float('nan')):.4f}"
                         f", val loss {losses.get('val', float('nan')):.4f}")
        print(f"  (trained for {iteration} iterations{loss_note})")
    print(f"Trainable parameters: {model.count_trainable_parameters():,}")
    print(f"Starting prompt: {args.prompt!r}")
    print(f"Generation settings: max_new_tokens={args.max_new_tokens}, "
          f"temperature={args.temperature}")

    generated_text = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    # Sanity check: exactly max_new_tokens NEW characters were sampled
    # (for an empty prompt the single seed character is not counted).
    expected_new = args.max_new_tokens
    prompt_len = len(args.prompt) if args.prompt else 1  # seed char
    actual_new = len(generated_text) - prompt_len
    if actual_new != expected_new:
        raise RuntimeError(
            f"Generation produced {actual_new} new characters, "
            f"expected {expected_new}."
        )

    print("-" * 60)
    print(generated_text)
    print("-" * 60)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(generated_text, encoding="utf-8")
    print(f"Generated text saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
