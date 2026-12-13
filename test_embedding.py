"""Tests for src/embedding.py (TokenAndPositionEmbedding).

Run from the project root with:
    uv run python test_embedding.py

Checks:
  1. The embedding module initializes successfully.
  2. Token embedding table has shape (65, 128).
  3. Position embedding table has shape (128, 128).
  4. Input (64, 128) produces output (64, 128, 128).
  5. Output is on the same device as the input (CUDA if available).
  6. Output uses a floating-point dtype.
  7. A sequence shorter than block_size also works.
  8. A sequence longer than block_size raises a clear ValueError.
  9. Backpropagation populates gradients for both embedding tables.
 10. (bonus) Output vector == token vector + position vector, and the
     same token at different positions gets different vectors.

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import sys
from pathlib import Path

# Make `src/embedding.py` importable when run as `python test_embedding.py`.
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from embedding import TokenAndPositionEmbedding  # noqa: E402

# Same device convention as src/dataset.py: CUDA (first GPU) if
# available, otherwise CPU. ":0" makes device comparisons exact.
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

VOCAB_SIZE = 65
EMBEDDING_DIM = 128
BLOCK_SIZE = 128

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


def make_model() -> TokenAndPositionEmbedding:
    """Build a fresh embedding module on the selected device."""
    return TokenAndPositionEmbedding(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        block_size=BLOCK_SIZE,
    ).to(DEVICE)


def random_ids(batch: int, seq_len: int) -> torch.Tensor:
    """Random valid token IDs (long dtype, on DEVICE) for testing."""
    return torch.randint(
        low=0, high=VOCAB_SIZE, size=(batch, seq_len),
        dtype=torch.long, device=DEVICE,
    )


def main() -> int:
    # Fixed seed so random test inputs are reproducible.
    torch.manual_seed(42)

    print("=" * 70)
    print(f"INDRI embedding tests (device: {DEVICE})")
    print("=" * 70)

    # --- 1. Module initializes successfully -------------------------------
    model = make_model()
    check(
        "1. Embedding module initializes successfully",
        isinstance(model, nn.Module)
        and model.vocab_size == VOCAB_SIZE
        and model.embedding_dim == EMBEDDING_DIM
        and model.block_size == BLOCK_SIZE,
        f"vocab_size={model.vocab_size}, embedding_dim="
        f"{model.embedding_dim}, block_size={model.block_size}",
    )

    # --- 2. Token embedding table shape (65, 128) --------------------------
    token_shape = tuple(model.token_embedding.weight.shape)
    check(
        "2. Token embedding table has shape (65, 128)",
        token_shape == (VOCAB_SIZE, EMBEDDING_DIM),
        f"token_embedding.weight shape={token_shape}",
    )

    # --- 3. Position embedding table shape (128, 128) ----------------------
    position_shape = tuple(model.position_embedding.weight.shape)
    check(
        "3. Position embedding table has shape (128, 128)",
        position_shape == (BLOCK_SIZE, EMBEDDING_DIM),
        f"position_embedding.weight shape={position_shape}",
    )

    # --- 4/5/6. Full-size forward pass: shape, device, dtype ---------------
    token_ids = random_ids(batch=64, seq_len=128)
    output = model(token_ids)

    check(
        "4. Input (64, 128) produces output (64, 128, 128)",
        tuple(output.shape) == (64, 128, EMBEDDING_DIM),
        f"input={tuple(token_ids.shape)} -> output={tuple(output.shape)}",
    )
    check(
        "5. Output is on the same device as the input",
        output.device == token_ids.device == DEVICE,
        f"input device={token_ids.device}, output device={output.device}",
    )
    check(
        "6. Output uses a floating-point dtype",
        output.dtype.is_floating_point,
        f"output dtype={output.dtype}",
    )

    # --- 7. Shorter-than-block_size sequence works --------------------------
    short_ids = random_ids(batch=8, seq_len=10)
    short_output = model(short_ids)
    check(
        "7. Shorter sequence (8, 10) also works",
        tuple(short_output.shape) == (8, 10, EMBEDDING_DIM)
        and short_output.device == DEVICE,
        f"input={tuple(short_ids.shape)} -> "
        f"output={tuple(short_output.shape)}",
    )

    # --- 8. Too-long sequence raises a clear ValueError ----------------------
    too_long_ids = random_ids(batch=2, seq_len=BLOCK_SIZE + 1)  # 129 > 128
    check_raises(
        "8. Sequence longer than block_size raises ValueError",
        lambda: model(too_long_ids),
        ValueError,
    )

    # --- 9. Backpropagation populates embedding gradients --------------------
    # Fresh model so its parameters definitely start with .grad is None.
    # Loss = mean of all outputs: a simple scalar we can differentiate.
    # After backward(), PyTorch should have filled .grad for BOTH tables
    # with finite, non-zero values — proving gradients can flow into the
    # embeddings during real training later.
    grad_model = make_model()
    grad_output = grad_model(random_ids(batch=64, seq_len=128))
    loss = grad_output.mean()
    loss.backward()

    token_grad = grad_model.token_embedding.weight.grad
    position_grad = grad_model.position_embedding.weight.grad
    grads_ok = (
        token_grad is not None
        and position_grad is not None
        and token_grad.shape == grad_model.token_embedding.weight.shape
        and position_grad.shape == grad_model.position_embedding.weight.shape
        and bool(torch.isfinite(token_grad).all())
        and bool(torch.isfinite(position_grad).all())
        and float(token_grad.abs().sum()) > 0.0
        and float(position_grad.abs().sum()) > 0.0
    )
    check(
        "9. Backpropagation populates both embedding gradients",
        grads_ok,
        f"loss={loss.item():.6f}; token grad sum|.|="
        f"{float(token_grad.abs().sum()):.4f} "
        f"{tuple(token_grad.shape) if token_grad is not None else None}, "
        f"position grad sum|.|="
        f"{float(position_grad.abs().sum()):.4f} "
        f"{tuple(position_grad.shape) if position_grad is not None else None}",
    )

    # --- 10. (bonus) Output is literally token vector + position vector -----
    # Same token ID at two different positions must give different output
    # vectors — that difference is purely the positional embedding.
    probe = make_model()
    probe_ids = torch.tensor([[7, 7, 7]], dtype=torch.long, device=DEVICE)
    probe_out = probe(probe_ids)  # shape (1, 3, 128)

    expected_pos0 = (
        probe.token_embedding.weight[7] + probe.position_embedding.weight[0]
    )
    addition_ok = torch.allclose(probe_out[0, 0], expected_pos0)
    positions_differ = not torch.allclose(probe_out[0, 0], probe_out[0, 1])
    check(
        "10. Output = token vector + position vector (bonus)",
        addition_ok and positions_differ,
        "token 7 at position 0 vs 1 differ only by positional embedding",
    )

    # --- Summary -------------------------------------------------------------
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
