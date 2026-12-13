"""Tests for src/dataset.py.

Run from the project root with:
    uv run python test_dataset.py

Checks:
  1. Dataset loads successfully.
  2. Tokenization produces valid token IDs.
  3. Train/validation splits are non-empty (and ~90%/10%).
  4. Train and validation source ranges do not overlap.
  5. get_batch returns the expected shapes (64, 128).
  6. Both tensors use torch.long.
  7. Both tensors are on the selected device.
  8. Targets are shifted by exactly one token vs. inputs.
  9. Batch generation works for both "train" and "val".
 10. An invalid split name raises a clear ValueError.

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import sys
from pathlib import Path

# Make `src/dataset.py` (and its sibling `src/tokenizer.py`) importable.
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

import dataset  # noqa: E402  (importing it runs dataset initialization)


RESULTS: list[tuple[str, bool]] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    """Record and print one PASS/FAIL result."""
    status = "PASS" if condition else "FAIL"
    suffix = f" | {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")
    RESULTS.append((name, bool(condition)))
    return bool(condition)


def check_raises(name: str, fn, expected) -> bool:
    """Record PASS only if calling fn() raises the expected exception."""
    try:
        fn()
    except expected as error:
        return check(name, True, f"raised {type(error).__name__}: {error}")
    except Exception as error:  # wrong exception type
        return check(name, False,
                     f"raised {type(error).__name__} instead: {error}")
    return check(name, False, "no exception was raised")


def main() -> int:
    # Fixed seed so the random batch draws in this test are reproducible.
    torch.manual_seed(42)

    print("=" * 70)
    print("INDRI dataset tests")
    print("=" * 70)

    # --- 1. Dataset loads successfully ------------------------------------
    # (Importing dataset at the top of this file already ran the loading;
    #  reaching this point means it succeeded.)
    raw_text = (PROJECT_ROOT / "data" / "input.txt").read_text(encoding="utf-8")
    check(
        "1. Dataset loads successfully",
        len(dataset.data) > 0 and dataset.tokenizer is not None,
        f"{len(dataset.data):,} tokens from {len(raw_text):,} characters; "
        f"vocab size {dataset.tokenizer.vocab_size}",
    )

    # --- 2. Tokenization produces valid token IDs -------------------------
    all_ids = dataset.data.tolist()
    ids_valid = (
        len(all_ids) == len(raw_text)
        and min(all_ids) >= 0
        and max(all_ids) < dataset.tokenizer.vocab_size
        and dataset.tokenizer.decode(all_ids[:200]) == raw_text[:200]
    )
    check(
        "2. Tokenization produces valid token IDs",
        ids_valid,
        f"ID range [{min(all_ids)}, {max(all_ids)}] within "
        f"[0, {dataset.tokenizer.vocab_size - 1}]; decode spot-check OK",
    )

    # --- 3. Splits are non-empty and ~90%/10% -----------------------------
    n_total = len(dataset.data)
    n_train = len(dataset.train_data)
    n_val = len(dataset.val_data)
    expected_train = int(n_total * 0.9)
    check(
        "3. Train/val splits are non-empty (~90% / 10%)",
        n_train > 0 and n_val > 0 and n_train == expected_train
        and n_train + n_val == n_total,
        f"train={n_train:,} ({n_train / n_total:.1%}), "
        f"val={n_val:,} ({n_val / n_total:.1%})",
    )

    # --- 4. Split source ranges do not overlap ----------------------------
    # train must be exactly data[0:n_train] and val exactly
    # data[n_train:], i.e. ranges [0, n_train) and [n_train, N)
    # share no positions and together cover the whole dataset.
    ranges_disjoint = (
        torch.equal(dataset.train_data, dataset.data[:n_train])
        and torch.equal(dataset.val_data, dataset.data[n_train:])
        and n_train + n_val == n_total
    )
    check(
        "4. Train/val source ranges do not overlap",
        ranges_disjoint,
        f"train=[0, {n_train:,}), val=[{n_train:,}, {n_total:,})",
    )

    # --- Generate one batch per split (used by checks 5-9) -----------------
    x_train, y_train = dataset.get_batch("train")
    x_val, y_val = dataset.get_batch("val")

    # --- 5. Expected shapes ------------------------------------------------
    expected_shape = (dataset.batch_size, dataset.block_size)  # (64, 128)
    check(
        "5. get_batch returns expected shapes (64, 128)",
        tuple(x_train.shape) == expected_shape
        and tuple(y_train.shape) == expected_shape
        and tuple(x_val.shape) == expected_shape
        and tuple(y_val.shape) == expected_shape,
        f"x_train={tuple(x_train.shape)}, y_train={tuple(y_train.shape)}, "
        f"x_val={tuple(x_val.shape)}, y_val={tuple(y_val.shape)}",
    )

    # --- 6. torch.long dtype ----------------------------------------------
    check(
        "6. Both tensors use torch.long",
        x_train.dtype == torch.long and y_train.dtype == torch.long
        and x_val.dtype == torch.long and y_val.dtype == torch.long,
        f"x dtype={x_train.dtype}, y dtype={y_train.dtype}",
    )

    # --- 7. Tensors on the selected device ---------------------------------
    check(
        "7. Batches are on the selected device",
        x_train.device == dataset.device and y_train.device == dataset.device
        and x_val.device == dataset.device and y_val.device == dataset.device,
        f"device={dataset.device} (cuda available: "
        f"{torch.cuda.is_available()})",
    )

    # --- 8. Target shifted by exactly one token ----------------------------
    # If y is x shifted by one position, then y[:, :-1] must equal
    # x[:, 1:] element-for-element (every target except the last is the
    # next input token). The decoded rows show the same relationship.
    def is_shifted_by_one(x: torch.Tensor, y: torch.Tensor) -> bool:
        return bool(torch.equal(y[:, :-1], x[:, 1:]))

    shifted_ok = is_shifted_by_one(x_train, y_train) and is_shifted_by_one(x_val, y_val)
    first_x = dataset.tokenizer.decode(x_train[0].tolist())
    first_y = dataset.tokenizer.decode(y_train[0].tolist())
    check(
        "8. Targets shifted by exactly one token",
        shifted_ok,
        f"y[:, :-1] == x[:, 1:] for both splits; "
        f"decoded x[0]={first_x[:40]!r}... y[0]={first_y[:40]!r}...",
    )

    # --- 9. Both splits generate batches -----------------------------------
    # (Reaching here with train and val batches above proves both work;
    #  draw fresh batches to confirm repeated calls also succeed.)
    x_train2, y_train2 = dataset.get_batch("train")
    x_val2, y_val2 = dataset.get_batch("val")
    check(
        "9. Batch generation works for train and val",
        tuple(x_train2.shape) == expected_shape
        and tuple(y_train2.shape) == expected_shape
        and tuple(x_val2.shape) == expected_shape
        and tuple(y_val2.shape) == expected_shape,
        "second train/val batches generated successfully",
    )

    # --- 10. Invalid split raises a clear error (bonus) --------------------
    check_raises(
        "10. Invalid split name raises ValueError",
        lambda: dataset.get_batch("test"),
        ValueError,
    )

    # --- Summary ------------------------------------------------------------
    print("-" * 70)
    passed = sum(1 for _, ok in RESULTS if ok)
    print(f"RESULT: {passed}/{len(RESULTS)} checks passed")
    if passed == len(RESULTS):
        print("OVERALL: PASS")
        return 0
    failed = [name for name, ok in RESULTS if not ok]
    print(f"OVERALL: FAIL ({failed})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
