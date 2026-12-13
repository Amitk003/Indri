"""Tests for src/model.py (IndriGPT complete language model).

Run from the project root with:
    uv run python test_model.py

Checks:
  1. Model initializes successfully.
  2. Output shape is (64, 128, 65) for a full-size batch.
  3. Shorter sequences work.
  4. Smaller batch sizes work.
  5. Output stays on CUDA when the input is on CUDA.
  6. Output uses a floating-point dtype.
  7. Logits contain only finite values (no NaN/inf).
  8. Backpropagation reaches embeddings, every TransformerBlock, the
     final LayerNorm, and the output projection.
  9. Sequences longer than block_size raise a clear ValueError.
 10. Trainable parameter count is positive and matches the actual sum
     of parameter elements.
 11. Eval mode is deterministic for repeated inputs.
 12. (bonus) Architecture is embedding -> 4 blocks -> final LayerNorm
     -> Linear(128 -> 65) head.
 13. (bonus) Invalid configuration (num_layers=0) raises ValueError.

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import sys
from pathlib import Path

# Make the sibling modules in src/ importable (model imports embedding
# and transformer_block, which in turn imports attention).
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from embedding import TokenAndPositionEmbedding  # noqa: E402
from model import IndriGPT  # noqa: E402
from transformer_block import TransformerBlock  # noqa: E402

# Same device convention as the previous components.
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


def make_model() -> IndriGPT:
    """Build a fresh default-config model on the selected device."""
    return IndriGPT(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        block_size=BLOCK_SIZE,
        num_heads=4,
        num_layers=4,
        dropout=0.1,
    ).to(DEVICE)


def random_ids(batch: int, seq_len: int) -> torch.Tensor:
    """Random valid token IDs (long dtype, on DEVICE) for testing."""
    return torch.randint(
        low=0, high=VOCAB_SIZE, size=(batch, seq_len),
        dtype=torch.long, device=DEVICE,
    )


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
    print(f"INDRI model tests (device: {DEVICE})")
    print("=" * 70)

    # --- 1. Model initializes successfully -----------------------------------
    model = make_model()
    check(
        "1. Model initializes successfully",
        isinstance(model, nn.Module)
        and model.vocab_size == VOCAB_SIZE
        and model.embedding_dim == EMBEDDING_DIM
        and model.block_size == BLOCK_SIZE
        and model.num_heads == 4
        and model.num_layers == 4,
        f"vocab_size={model.vocab_size}, embedding_dim="
        f"{model.embedding_dim}, block_size={model.block_size}, "
        f"num_heads={model.num_heads}, num_layers={model.num_layers}",
    )

    # --- 2-7. Forward-pass behavior on the full-size batch --------------------
    token_ids = random_ids(batch=64, seq_len=128)
    logits = model(token_ids)

    check(
        "2. Output shape is (64, 128, 65)",
        tuple(logits.shape) == (64, 128, VOCAB_SIZE),
        f"input={tuple(token_ids.shape)} -> logits={tuple(logits.shape)}",
    )

    short_logits = model(random_ids(batch=4, seq_len=10))
    check(
        "3. Shorter sequences work",
        tuple(short_logits.shape) == (4, 10, VOCAB_SIZE),
        f"output={tuple(short_logits.shape)}",
    )

    small_batch_logits = model(random_ids(batch=2, seq_len=128))
    check(
        "4. Smaller batch sizes work",
        tuple(small_batch_logits.shape) == (2, 128, VOCAB_SIZE),
        f"output={tuple(small_batch_logits.shape)}",
    )

    check(
        "5. Output stays on CUDA when input is on CUDA",
        logits.device == token_ids.device == DEVICE,
        f"input device={token_ids.device}, logits device={logits.device}",
    )

    check(
        "6. Output uses a floating-point dtype",
        logits.dtype.is_floating_point,
        f"logits dtype={logits.dtype}",
    )

    check(
        "7. Logits contain only finite values (no NaN/inf)",
        bool(torch.isfinite(logits).all()),
        f"logit range [{logits.min().item():.3f}, "
        f"{logits.max().item():.3f}]",
    )

    # --- 8. Backpropagation reaches every part of the model -------------------
    # Fresh model in train mode. Loss = mean of logits; after backward(),
    # gradients must exist (finite, non-zero) for: the embedding tables,
    # EACH of the 4 TransformerBlocks, the final LayerNorm, and the
    # output projection.
    grad_model = make_model()
    loss = grad_model(random_ids(batch=64, seq_len=128)).mean()
    loss.backward()

    embedding_grads = grads_ok(grad_model.token_and_position_embedding)
    block_grads = [
        grads_ok(block) for block in grad_model.transformer_blocks
    ]
    final_ln_grads = grads_ok(grad_model.final_layer_norm)
    head_grads = grads_ok(grad_model.output_projection)
    check(
        "8. Backprop reaches embeddings, all blocks, final LN, head",
        embedding_grads
        and all(block_grads)
        and final_ln_grads
        and head_grads,
        f"loss={loss.item():.6f}; embeddings={embedding_grads}, "
        f"blocks={block_grads}, final_layer_norm={final_ln_grads}, "
        f"output_projection={head_grads}",
    )

    # --- 9. Too-long sequence raises a clear ValueError -------------------------
    too_long_ids = random_ids(batch=2, seq_len=BLOCK_SIZE + 1)  # 129 > 128
    check_raises(
        "9. Sequence longer than block_size raises ValueError",
        lambda: model(too_long_ids),
        ValueError,
    )

    # --- 10. Parameter count is correct ------------------------------------------
    reported = model.count_trainable_parameters()
    actual = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    check(
        "10. Trainable parameter count matches actual parameter elements",
        reported > 0 and reported == actual,
        f"count_trainable_parameters()={reported:,}, "
        f"actual sum={actual:,}",
    )

    # --- 11. Eval mode is deterministic ---------------------------------------------
    model.eval()
    with torch.no_grad():
        first = model(token_ids)
        second = model(token_ids)
    deterministic = torch.equal(first, second)
    model.train()
    check(
        "11. Eval mode produces deterministic output",
        deterministic,
        "same input -> bit-identical logits on repeated passes (eval)",
    )

    # --- 12. (bonus) Architecture follows the specification --------------------------
    architecture_ok = (
        isinstance(model.token_and_position_embedding,
                   TokenAndPositionEmbedding)
        and isinstance(model.transformer_blocks, nn.ModuleList)
        and len(model.transformer_blocks) == 4
        and all(isinstance(b, TransformerBlock)
                for b in model.transformer_blocks)
        and isinstance(model.final_layer_norm, nn.LayerNorm)
        and tuple(model.final_layer_norm.normalized_shape)
        == (EMBEDDING_DIM,)
        and isinstance(model.output_projection, nn.Linear)
        and tuple(model.output_projection.weight.shape)
        == (VOCAB_SIZE, EMBEDDING_DIM)  # Linear weight: (out=65, in=128)
    )
    check(
        "12. Architecture: embedding -> 4 blocks -> final LN -> head (bonus)",
        architecture_ok,
        f"{len(model.transformer_blocks)} TransformerBlocks, "
        f"head weight shape="
        f"{tuple(model.output_projection.weight.shape)}",
    )

    # --- 13. (bonus) Invalid configuration is rejected --------------------------------
    check_raises(
        "13. Invalid configuration (num_layers=0) raises ValueError",
        lambda: IndriGPT(num_layers=0),
        ValueError,
    )

    # --- Summary ------------------------------------------------------------------------
    print("-" * 70)
    passed = sum(1 for _, ok in RESULTS if ok)
    print(f"RESULT: {passed}/{len(RESULTS)} checks passed")
    print(f"Total trainable parameters: {reported:,}")
    if passed == len(RESULTS):
        print("OVERALL: PASS")
        return 0
    failed = [name for name, ok in RESULTS if not ok]
    print(f"OVERALL: FAIL ({failed})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
