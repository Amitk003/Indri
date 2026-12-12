"""Smoke test for src/tokenizer.py.

Run from the project root with:
    uv run python test_tokenizer.py

Loads data/input.txt, builds a CharacterTokenizer from it, then checks:
  1. Encoding/decoding a sample sentence reproduces the sentence exactly.
  2. Encoding/decoding the entire training dataset reproduces it exactly.
  3. Unknown characters and invalid token IDs raise clear errors.
"""

import sys
from pathlib import Path

# Make `src/tokenizer.py` importable when run as `python test_tokenizer.py`.
# (src/ is not an installed package, so add it to the import path explicitly.)
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tokenizer import CharacterTokenizer  # noqa: E402


def main() -> None:
    # --- Load the full training text -------------------------------------
    data_path = PROJECT_ROOT / "data" / "input.txt"
    text = data_path.read_text(encoding="utf-8")
    print(f"Loaded {data_path.name}: {len(text):,} characters")

    # --- Build the tokenizer ---------------------------------------------
    tokenizer = CharacterTokenizer(text)
    print(f"Vocabulary size: {tokenizer.vocab_size} "
          f"(len(tokenizer) = {len(tokenizer)})")
    print(f"Vocabulary (sorted): {tokenizer.vocab!r}")

    # --- Test 1: encode + decode a sample sentence ------------------------
    sample = "To be, or not to be: that is the question."
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)
    assert decoded == sample, (
        f"Sample round-trip failed:\n  original: {sample!r}\n"
        f"  decoded:  {decoded!r}"
    )
    print(f"\nSample sentence: {sample!r}")
    print(f"Encoded ({len(encoded)} token IDs): {encoded}")
    print(f"Decoded: {decoded!r}")
    print("PASS: sample sentence round-trip matches exactly")

    # --- Test 2: round-trip the entire training dataset -------------------
    all_ids = tokenizer.encode(text)
    reconstructed = tokenizer.decode(all_ids)
    assert len(all_ids) == len(text), (
        f"Expected {len(text)} token IDs, got {len(all_ids)}"
    )
    assert reconstructed == text, (
        "Full dataset round-trip failed: reconstructed text differs "
        "from the original text."
    )
    print(f"\nEncoded entire dataset: {len(text):,} characters "
          f"-> {len(all_ids):,} token IDs")
    print("PASS: full dataset round-trip matches exactly")

    # --- Test 3: clear errors for unknown input ---------------------------
    try:
        tokenizer.encode("Hello #")  # '#' never appears in input.txt
    except ValueError as error:
        print(f"\nPASS: unknown character raises ValueError: {error}")
    else:
        raise AssertionError("encode() should have raised ValueError "
                             "for an unknown character")

    try:
        tokenizer.decode([tokenizer.vocab_size])  # first invalid ID
    except ValueError as error:
        print(f"PASS: invalid token ID raises ValueError: {error}")
    else:
        raise AssertionError("decode() should have raised ValueError "
                             "for an invalid token ID")

    print("\nAll tokenizer tests passed.")


if __name__ == "__main__":
    main()
