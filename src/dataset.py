"""Dataset preparation and batching for INDRI.

This module is loaded once (on import) and prepares everything the
future training loop will need:

  1. Read ``data/input.txt``.
  2. Build a :class:`~tokenizer.CharacterTokenizer` from that text and
     encode the whole text into integer token IDs.
  3. Split the IDs into a 90% training part and a 10% validation part.
  4. Provide :func:`get_batch`, which draws random short sequences
     ("batches") from either split together with their targets.

Design notes for beginners:

  * Everything lives at module level on purpose: there is no custom
    class hierarchy to learn, just a few variables and one function.
  * The full tokenized dataset (``data``, ``train_data``, ``val_data``)
    stays on the CPU as ``torch.long`` tensors. Only the small batches
    produced by :func:`get_batch` are moved to the GPU (if available),
    which is where the model will consume them later.
  * Because tokenization is character-level, one token ID == one
    character, so ``len(data)`` is also the number of characters.
"""

from pathlib import Path

import torch

# Import the sibling tokenizer module. This file lives in ``src/`` next
# to ``tokenizer.py``; the fallback import keeps it working when the
# project is used as a package (``src.dataset``).
try:
    from tokenizer import CharacterTokenizer
except ImportError:  # pragma: no cover - fallback for package-style imports
    from src.tokenizer import CharacterTokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Number of independent sequences in one batch.
batch_size = 64

# Length (in tokens/characters) of each input/target sequence.
# The model will see context of this many characters at a time.
block_size = 128

# Fraction of the tokenized text reserved for validation.
# The remaining 90% is used for training.
VAL_FRACTION = 0.10

# Device selection: use the CUDA GPU when PyTorch can see one,
# otherwise fall back to the CPU. This is printed below, during
# dataset initialization (i.e. when this module loads).
# Note the explicit ":0": it selects the first GPU and makes `device`
# compare equal to a batch tensor's device. PyTorch treats
# torch.device("cuda") and torch.device("cuda:0") as unequal objects
# even though they refer to the same GPU.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---------------------------------------------------------------------------
# Load the text, build the tokenizer, and encode everything to IDs
# ---------------------------------------------------------------------------

# Resolve data/input.txt relative to this file (src/../data/input.txt),
# so the module works no matter which directory Python was launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "input.txt"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset file not found: {DATA_PATH}. "
        f"Expected the Tiny Shakespeare text at data/input.txt."
    )

text = DATA_PATH.read_text(encoding="utf-8")

# The tokenizer's vocabulary comes from this exact text, so every
# character in the data is guaranteed to have an ID.
tokenizer = CharacterTokenizer(text)

# Encode the complete text into a list of integer IDs, then convert it
# to a 1-D torch tensor of dtype torch.long ("int64"). torch.long is
# required later because token IDs are used as indices (e.g. for
# embedding lookups), and PyTorch index tensors must be long.
encoded_ids = tokenizer.encode(text)
data = torch.tensor(encoded_ids, dtype=torch.long)

# ---------------------------------------------------------------------------
# Train/validation split (contiguous 90% / 10%)
# ---------------------------------------------------------------------------
# The split is a simple slice of the token list:
#
#   data = [ train_data ............ | val_data ... ]
#             0 .......... n_train     n_train .... N
#
# Slicing by position is DETERMINISTIC: the same text always produces
# exactly the same split, with no shuffling and no random seed needed.
# The two ranges are disjoint by construction, so validation data is
# never seen during training and no batch can cross the boundary
# (get_batch draws positions only inside the chosen split).
n = len(data)
n_train = int(n * (1.0 - VAL_FRACTION))  # floor of 90% of N

train_data = data[:n_train]   # first 90% of the tokens
val_data = data[n_train:]     # last 10% of the tokens


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------

def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one random batch of inputs (x) and targets (y).

    Args:
        split: ``"train"`` to sample from the training data or
            ``"val"`` to sample from the validation data.

    Returns:
        ``(x, y)`` where both tensors have shape
        ``(batch_size, block_size)`` == ``(64, 128)`` and dtype
        ``torch.long``, and both live on ``device`` (CUDA if available).

        ``x`` holds the input sequences and ``y`` holds the same
        sequences shifted one token to the right, i.e. for a starting
        position ``i``::

            x[k] = data[i     : i + block_size]
            y[k] = data[i + 1 : i + block_size + 1]

        so ``y[k][t]`` is the token that should follow ``x[k][t]``.
        That next-token prediction task is exactly what the language
        model will be trained to do.

    Raises:
        ValueError: If ``split`` is not ``"train"`` or ``"val"``.
    """
    # Pick which slice of the token list to sample from.
    if split == "train":
        split_data = train_data
    elif split == "val":
        split_data = val_data
    else:
        raise ValueError(
            f"get_batch() split must be 'train' or 'val', got {split!r}."
        )

    # A start position i needs room for block_size inputs plus one
    # extra token for the final target, so i may range over
    # 0 .. len(split_data) - block_size - 1 (inclusive).
    # torch.randint's upper bound is EXCLUSIVE, hence high=... below.
    # This guarantees no sequence ever crosses the split boundary.
    high = len(split_data) - block_size
    if high <= 0:
        raise ValueError(
            f"Split {split!r} has only {len(split_data)} tokens, which is "
            f"not enough to build sequences of block_size={block_size} "
            f"(plus one shifted target token)."
        )

    # Random starting positions, one per sequence in the batch.
    # Result shape: (batch_size,) == (64,)
    ix = torch.randint(low=0, high=high, size=(batch_size,))

    # Collect one input slice and its shifted target slice per row.
    # Each slice has shape (block_size,) == (128,), and torch.stack
    # piles the 64 rows on top of each other -> shape (64, 128).
    #   Dim 0 (64)  = batch dimension: independent sequences.
    #   Dim 1 (128) = position within the sequence (time/context).
    x = torch.stack([split_data[i : i + block_size] for i in ix])
    y = torch.stack([split_data[i + 1 : i + block_size + 1] for i in ix])

    # Move the (small) batches onto the GPU when one is available.
    # The full dataset stays on the CPU; only x/y travel to the device,
    # keeping GPU memory free for the model itself.
    x = x.to(device)
    y = y.to(device)
    return x, y


if __name__ == "__main__":
    # Quick manual demo: python src/dataset.py (or import this module)
    print(f"Loaded {DATA_PATH} ({len(text):,} characters)")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Total tokens: {n:,} | train: {len(train_data):,} "
          f"({len(train_data) / n:.1%}) | val: {len(val_data):,} "
          f"({len(val_data) / n:.1%})")

    demo_x, demo_y = get_batch("train")
    print(f"\nBatch shapes: x={tuple(demo_x.shape)}, y={tuple(demo_y.shape)}")
    print(f"Batch dtypes: x={demo_x.dtype}, y={demo_y.dtype}")
    print(f"Batch device: x={demo_x.device}, y={demo_y.device}")
    # Show the first sequence: y is the same text shifted by one character.
    print(f"\nx[0] decoded: {tokenizer.decode(demo_x[0].tolist())!r}")
    print(f"y[0] decoded: {tokenizer.decode(demo_y[0].tolist())!r}")
