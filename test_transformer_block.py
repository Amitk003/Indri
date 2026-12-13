"""Tests for src/transformer_block.py (FeedForward + TransformerBlock).

Run from the project root with:
    uv run python test_transformer_block.py

Checks:
  1. FeedForward initializes successfully.
  2. FeedForward maps (64, 128, 128) to the same shape.
  3. FeedForward works with shorter sequences.
  4. TransformerBlock initializes successfully (and reuses the existing
     MultiHeadSelfAttention with the expected configuration).
  5. TransformerBlock maps (64, 128, 128) to the same shape.
  6. TransformerBlock works with smaller batch sizes.
  7. TransformerBlock works with shorter sequences.
  8. Output remains on the same device as the input.
  9. Output uses a floating-point dtype.
 10. Backpropagation populates gradients on attention, FeedForward and
     both LayerNorms.
 11. A sequence longer than block_size raises a clear ValueError.
 12. In eval mode, repeated forward passes are identical (deterministic).
 13. (bonus) FeedForward's internal widths are 128 -> 512 -> 128.

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import sys
from pathlib import Path

# Make the sibling modules in src/ importable (transformer_block imports
# attention from the same directory).
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from attention import MultiHeadSelfAttention  # noqa: E402
from transformer_block import FeedForward, TransformerBlock  # noqa: E402

# Same device convention as the previous components.
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

EMBEDDING_DIM = 128
NUM_HEADS = 4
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


def make_block() -> TransformerBlock:
    """Build a fresh TransformerBlock on the selected device."""
    return TransformerBlock(
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        block_size=BLOCK_SIZE,
        dropout=0.1,
    ).to(DEVICE)


def random_input(batch: int, seq_len: int) -> torch.Tensor:
    """Random float input of shape (batch, seq_len, embedding_dim)."""
    return torch.randn(batch, seq_len, EMBEDDING_DIM, device=DEVICE)


def grads_ok(module: nn.Module) -> bool:
    """True if every parameter of module has a finite, non-zero grad."""
    params = list(module.parameters())
    if len(params) == 0:
        return False
    for param in params:
        grad = param.grad
        if (
            grad is None
            or grad.shape != param.shape
            or not bool(torch.isfinite(grad).all())
            or float(grad.abs().sum()) == 0.0
        ):
            return False
    return True


def main() -> int:
    # Fixed seed so random weights/inputs are reproducible across runs.
    torch.manual_seed(42)

    print("=" * 70)
    print(f"INDRI TransformerBlock tests (device: {DEVICE})")
    print("=" * 70)

    # --- 1. FeedForward initializes -----------------------------------------
    feed_forward = FeedForward(
        embedding_dim=EMBEDDING_DIM, expansion_factor=4, dropout=0.1
    ).to(DEVICE)
    check(
        "1. FeedForward initializes successfully",
        isinstance(feed_forward, nn.Module)
        and feed_forward.embedding_dim == EMBEDDING_DIM
        and feed_forward.expansion_factor == 4
        and feed_forward.hidden_dim == 512
        and feed_forward.dropout == 0.1,
        f"embedding_dim={feed_forward.embedding_dim}, "
        f"expansion_factor={feed_forward.expansion_factor}, "
        f"hidden_dim={feed_forward.hidden_dim}",
    )

    # --- 2/3. FeedForward shapes ----------------------------------------------
    x = random_input(batch=64, seq_len=128)
    ff_output = feed_forward(x)
    check(
        "2. FeedForward maps (64, 128, 128) to the same shape",
        tuple(ff_output.shape) == (64, 128, EMBEDDING_DIM),
        f"input={tuple(x.shape)} -> output={tuple(ff_output.shape)}",
    )

    short_x = random_input(batch=4, seq_len=10)
    short_ff_output = feed_forward(short_x)
    check(
        "3. FeedForward works with shorter sequences",
        tuple(short_ff_output.shape) == (4, 10, EMBEDDING_DIM),
        f"input={tuple(short_x.shape)} -> "
        f"output={tuple(short_ff_output.shape)}",
    )

    # --- 4. TransformerBlock initializes ---------------------------------------
    block = make_block()
    check(
        "4. TransformerBlock initializes successfully",
        isinstance(block, nn.Module)
        and isinstance(block.attention, MultiHeadSelfAttention)
        and block.attention.num_heads == NUM_HEADS
        and block.attention.block_size == BLOCK_SIZE
        and tuple(block.layer_norm1.normalized_shape) == (EMBEDDING_DIM,)
        and tuple(block.layer_norm2.normalized_shape) == (EMBEDDING_DIM,)
        and isinstance(block.feed_forward, FeedForward),
        "pre-LN block: LayerNorm1 -> existing attention, "
        "LayerNorm2 -> FeedForward, residuals around both",
    )

    # --- 5/6/7. TransformerBlock shapes -----------------------------------------
    block_output = block(x)
    check(
        "5. TransformerBlock maps (64, 128, 128) to the same shape",
        tuple(block_output.shape) == (64, 128, EMBEDDING_DIM),
        f"input={tuple(x.shape)} -> output={tuple(block_output.shape)}",
    )

    small_batch_output = block(random_input(batch=2, seq_len=128))
    check(
        "6. TransformerBlock works with smaller batch sizes",
        tuple(small_batch_output.shape) == (2, 128, EMBEDDING_DIM),
        f"output={tuple(small_batch_output.shape)}",
    )

    short_block_output = block(short_x)
    check(
        "7. TransformerBlock works with shorter sequences",
        tuple(short_block_output.shape) == (4, 10, EMBEDDING_DIM),
        f"input={tuple(short_x.shape)} -> "
        f"output={tuple(short_block_output.shape)}",
    )

    # --- 8/9. Device and dtype (from the full-size block run) --------------------
    check(
        "8. Output remains on the same device as the input",
        block_output.device == x.device == DEVICE,
        f"input device={x.device}, output device={block_output.device}",
    )
    check(
        "9. Output uses a floating-point dtype",
        block_output.dtype.is_floating_point,
        f"output dtype={block_output.dtype}",
    )

    # --- 10. Backpropagation reaches every sublayer -------------------------------
    # Fresh block in train mode (dropout active). After backward(), the
    # parameters of ALL FOUR groups must have finite, non-zero gradients:
    # attention, FeedForward, LayerNorm1 and LayerNorm2. Residual
    # connections are what let gradients reach the first LayerNorm too.
    grad_block = make_block()
    loss = grad_block(random_input(batch=64, seq_len=128)).mean()
    loss.backward()

    attention_grads = grads_ok(grad_block.attention)
    feed_forward_grads = grads_ok(grad_block.feed_forward)
    ln1_grads = grads_ok(grad_block.layer_norm1)
    ln2_grads = grads_ok(grad_block.layer_norm2)
    check(
        "10. Backpropagation reaches attention, FeedForward, both LayerNorms",
        attention_grads and feed_forward_grads and ln1_grads and ln2_grads,
        f"loss={loss.item():.6f}; attention={attention_grads}, "
        f"feed_forward={feed_forward_grads}, "
        f"layer_norm1={ln1_grads}, layer_norm2={ln2_grads}",
    )

    # --- 11. Too-long sequence raises a clear error -------------------------------
    too_long_x = random_input(batch=2, seq_len=BLOCK_SIZE + 1)  # 129 > 128
    check_raises(
        "11. Sequence longer than block_size raises ValueError",
        lambda: block(too_long_x),
        ValueError,
    )

    # --- 12. Eval mode is deterministic ---------------------------------------------
    # In eval mode dropout is off and every operation is deterministic,
    # so the same input must give bit-identical outputs on repeat calls.
    block.eval()
    with torch.no_grad():
        first = block(x)
        second = block(x)
    deterministic = torch.equal(first, second)
    block.train()
    check(
        "12. Eval-mode forward passes are identical (deterministic)",
        deterministic,
        "same input -> bit-identical output on repeated passes (eval)",
    )

    # --- 13. (bonus) FeedForward's internal widths ------------------------------------
    # nn.Linear weight shape is (out_features, in_features).
    check(
        "13. FeedForward widths are 128 -> 512 -> 128 (bonus)",
        tuple(feed_forward.input_projection.weight.shape) == (512, 128)
        and tuple(feed_forward.output_projection.weight.shape) == (128, 512)
        and isinstance(feed_forward.activation, nn.GELU),
        f"Linear1 weight={tuple(feed_forward.input_projection.weight.shape)}, "
        f"Linear2 weight="
        f"{tuple(feed_forward.output_projection.weight.shape)}, GELU present",
    )

    # --- Summary -----------------------------------------------------------------------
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
