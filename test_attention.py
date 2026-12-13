"""Tests for src/attention.py (MultiHeadSelfAttention).

Run from the project root with:
    uv run python test_attention.py

Checks:
  1. Module initializes successfully.
  2. Four heads x 32 dims per head are configured correctly.
  3. Input (64, 128, 128) produces output (64, 128, 128).
  4. Shorter sequences also work.
  5. Output is on the same device as the input (CUDA if available).
  6. Output uses a floating-point dtype.
  7. Causal masking: changing FUTURE inputs cannot change outputs at
     EARLIER positions (module in eval mode, dropout disabled).
  8. Backpropagation populates gradients on all attention parameters.
  9. A sequence longer than block_size raises a clear ValueError.
 10. A smaller batch size also works.
 11. (bonus) embedding_dim not divisible by num_heads raises ValueError.

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import sys
from pathlib import Path

# Make `src/attention.py` importable when run as `python test_attention.py`.
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from attention import MultiHeadSelfAttention  # noqa: E402

# Same device convention as src/dataset.py / src/embedding.py.
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
HEAD_DIM = 32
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


def make_attention() -> MultiHeadSelfAttention:
    """Build a fresh attention module on the selected device."""
    return MultiHeadSelfAttention(
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        block_size=BLOCK_SIZE,
        dropout=0.1,
    ).to(DEVICE)


def random_input(batch: int, seq_len: int) -> torch.Tensor:
    """Random float input of shape (batch, seq_len, embedding_dim)."""
    return torch.randn(batch, seq_len, EMBEDDING_DIM, device=DEVICE)


def main() -> int:
    # Fixed seed so random inputs/weights are reproducible across runs.
    torch.manual_seed(42)

    print("=" * 70)
    print(f"INDRI attention tests (device: {DEVICE})")
    print("=" * 70)

    # --- 1. Module initializes successfully -------------------------------
    attention = make_attention()
    check(
        "1. Attention module initializes successfully",
        isinstance(attention, nn.Module)
        and attention.embedding_dim == EMBEDDING_DIM
        and attention.block_size == BLOCK_SIZE,
        f"embedding_dim={attention.embedding_dim}, "
        f"block_size={attention.block_size}, dropout={attention.dropout}",
    )

    # --- 2. Four heads x 32 dimensions --------------------------------------
    check(
        "2. Four heads of 32 dimensions configured correctly",
        attention.num_heads == NUM_HEADS
        and attention.head_dim == HEAD_DIM
        and attention.num_heads * attention.head_dim == EMBEDDING_DIM,
        f"num_heads={attention.num_heads}, head_dim={attention.head_dim}, "
        f"scale=1/sqrt({attention.head_dim})={attention.scale:.4f}",
    )

    # --- 3/5/6. Full-size forward pass: shape, device, dtype ----------------
    x = random_input(batch=64, seq_len=128)
    output = attention(x)

    check(
        "3. Input (64, 128, 128) produces output (64, 128, 128)",
        tuple(output.shape) == (64, 128, EMBEDDING_DIM),
        f"input={tuple(x.shape)} -> output={tuple(output.shape)}",
    )

    # --- 4. Shorter sequences also work --------------------------------------
    short_x = random_input(batch=4, seq_len=10)
    short_output = attention(short_x)
    check(
        "4. Shorter sequence (4, 10, 128) also works",
        tuple(short_output.shape) == (4, 10, EMBEDDING_DIM)
        and short_output.device == DEVICE,
        f"input={tuple(short_x.shape)} -> output={tuple(short_output.shape)}",
    )

    # --- 5/6. Device and dtype (from the full-size run above) ----------------
    check(
        "5. Output is on the same device as the input",
        output.device == x.device == DEVICE,
        f"input device={x.device}, output device={output.device}",
    )
    check(
        "6. Output uses a floating-point dtype",
        output.dtype.is_floating_point,
        f"output dtype={output.dtype}",
    )

    # --- 7. Causal masking ----------------------------------------------------
    # eval() disables dropout, so the ONLY differences between the two
    # outputs can come from the inputs. We keep positions 0..63 identical
    # and completely replace positions 64..127 ("the future" relative to
    # positions < 64). With a correct causal mask, outputs at positions
    # 0..63 must be UNCHANGED, while outputs at positions >= 64 will
    # (almost certainly) change — proving the replacement really happened.
    attention.eval()
    cutoff = 64  # first "future" position that gets replaced
    x_original = random_input(batch=2, seq_len=128)
    x_modified = x_original.clone()
    x_modified[:, cutoff:, :] = torch.randn_like(x_modified[:, cutoff:, :]) * 5.0

    with torch.no_grad():
        out_original = attention(x_original)
        out_modified = attention(x_modified)

    earlier_unchanged = torch.allclose(
        out_original[:, :cutoff, :], out_modified[:, :cutoff, :], atol=1e-5
    )
    future_changed = not torch.allclose(
        out_original[:, cutoff:, :], out_modified[:, cutoff:, :], atol=1e-5
    )
    check(
        "7. Causal masking blocks future information",
        earlier_unchanged and future_changed,
        f"outputs at positions <{cutoff} unchanged after replacing "
        f"positions >={cutoff}; later outputs did change",
    )
    attention.train()  # restore training mode (dropout active again)

    # --- 8. Backpropagation populates gradients -------------------------------
    # Fresh module (train mode). Loss = mean of outputs; after backward(),
    # every parameter (Q/K/V/output projection weights AND biases) must
    # have a finite, non-zero gradient.
    grad_attention = make_attention()
    grad_output = grad_attention(random_input(batch=64, seq_len=128))
    loss = grad_output.mean()
    loss.backward()

    param_grads = list(grad_attention.named_parameters())
    grads_ok = len(param_grads) > 0
    for _name, param in param_grads:
        grad = param.grad
        if (
            grad is None
            or grad.shape != param.shape
            or not bool(torch.isfinite(grad).all())
            or float(grad.abs().sum()) == 0.0
        ):
            grads_ok = False
    check(
        "8. Backpropagation populates all attention gradients",
        grads_ok,
        f"loss={loss.item():.6f}; {len(param_grads)} parameter tensors "
        f"checked (Q/K/V/output weights+biases)",
    )

    # --- 9. Too-long sequence raises a clear ValueError ------------------------
    too_long_x = random_input(batch=2, seq_len=BLOCK_SIZE + 1)  # 129 > 128
    check_raises(
        "9. Sequence longer than block_size raises ValueError",
        lambda: attention(too_long_x),
        ValueError,
    )

    # --- 10. Smaller batch size works ------------------------------------------
    small_x = random_input(batch=2, seq_len=128)
    small_output = attention(small_x)
    check(
        "10. Smaller batch size (2, 128, 128) also works",
        tuple(small_output.shape) == (2, 128, EMBEDDING_DIM)
        and small_output.device == DEVICE,
        f"input={tuple(small_x.shape)} -> output={tuple(small_output.shape)}",
    )

    # --- 11. (bonus) indivisible embedding_dim/num_heads is rejected ----------
    check_raises(
        "11. embedding_dim not divisible by num_heads raises ValueError",
        lambda: MultiHeadSelfAttention(embedding_dim=126, num_heads=4),
        ValueError,
    )

    # --- Summary ---------------------------------------------------------------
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
