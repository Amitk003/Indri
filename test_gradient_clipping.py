"""Tests for global gradient-norm clipping in src/train.py.

Run from the project root with:
    uv run python test_gradient_clipping.py

Checks:
  1. Gradients below the threshold are left unchanged (and the
     returned norm is the true pre-clip norm).
  2. Gradients above the threshold are scaled down proportionally.
  3. The returned norm is the PRE-clip norm, while the live gradient
     norm after clipping does not exceed the maximum.
  4. Clipping sits in the correct place in the training loop:
     after loss.backward(), before optimizer.step().
  5. Invalid max_grad_norm values (0, negative, inf) are rejected by
     both the helper and TrainingConfig.validate().
  6. Integration: a tiny fresh training run produces finite losses
     and records max_grad_norm in its checkpoint.
  7. Integration: with a tiny threshold, every step in the final
     interval is reported as clipped (train() summary counters).
  8. Integration: resumed training with clipping works and records
     the resumed run's max_grad_norm.

Small synthetic gradients + tiny training runs in a temp directory;
the real checkpoints/ directory is never touched.

(The LR-schedule and checkpoint-resume suites are run separately as
regressions: test_lr_schedule.py, test_train_resume.py.)
"""

import math
import sys
import tempfile
from pathlib import Path

# Make src/ importable (train.py imports its sibling modules).
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import train as train_module  # noqa: E402
from config import TrainingConfig  # noqa: E402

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


class TinyModel(nn.Module):
    """Two-parameter model so gradients can be set by hand.

    Using a single Linear(2, 2, bias=False) weight [[3, 0], [0, 4]]
    gives a global gradient norm of exactly sqrt(3^2 + 4^2) = 5.
    """

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))

    def set_grads(self, a: float, b: float) -> None:
        self.weight.grad = torch.tensor([[a, 0.0], [0.0, b]])

    def global_grad_norm(self) -> float:
        return float(torch.linalg.vector_norm(self.weight.grad))


def main() -> int:
    print("=" * 70)
    print("INDRI gradient-clipping tests")
    print("=" * 70)

    model = TinyModel()

    # --- 1. Below threshold: unchanged, returned = true norm -----------------
    model.set_grads(3.0, 4.0)  # global norm = 5
    before = model.weight.grad.clone()
    returned_norm = train_module.clip_gradients(model, max_grad_norm=10.0)
    check(
        "1. Gradients below threshold remain unchanged",
        torch.equal(model.weight.grad, before)
        and math.isclose(returned_norm, 5.0, rel_tol=1e-6),
        f"returned norm = {returned_norm:.4f} (true norm 5.0), "
        f"grads unchanged: {torch.equal(model.weight.grad, before)}",
    )

    # --- 2/3. Above threshold: scaled down; return is PRE-clip norm ----------
    model.set_grads(3.0, 4.0)  # global norm = 5, threshold 1.0 -> scale 1/5
    returned_norm = train_module.clip_gradients(model, max_grad_norm=1.0)
    expected_grad = torch.tensor([[0.6, 0.0], [0.0, 0.8]])
    live_norm = model.global_grad_norm()
    check(
        "2. Gradients above threshold scaled down proportionally",
        torch.allclose(model.weight.grad, expected_grad, atol=1e-7),
        f"grads now {model.weight.grad.tolist()} (expected "
        f"{expected_grad.tolist()})",
    )
    check(
        "3. Returned norm is PRE-clip; live norm <= max afterwards",
        math.isclose(returned_norm, 5.0, rel_tol=1e-6)
        and returned_norm > 1.0
        and live_norm <= 1.0 + 1e-6,
        f"returned (pre-clip) = {returned_norm:.4f}, "
        f"live norm after = {live_norm:.6f} (max 1.0 + fp tolerance)",
    )

    # --- 4. Correct location in the training loop -------------------------------
    # Structural check on the actual source: within the training step,
    # backward() must come first, then clipping, then optimizer.step().
    source = (PROJECT_ROOT / "src" / "train.py").read_text(encoding="utf-8")
    step_start = source.index("# --- One training step")
    step_source = source[step_start:]
    idx_backward = step_source.index("loss.backward()")
    idx_clip = step_source.index("clip_gradients(model")
    idx_step = step_source.index("optimizer.step()")
    check(
        "4. Clipping applied after backward() and before optimizer.step()",
        idx_backward < idx_clip < idx_step,
        "order in training step: backward -> clip_grad_norm -> step",
    )

    # --- 5. Invalid max_grad_norm values ------------------------------------------
    model.set_grads(3.0, 4.0)
    check_raises(
        "5a. clip_gradients rejects max_grad_norm=0",
        lambda: train_module.clip_gradients(model, 0.0),
        ValueError,
    )
    check_raises(
        "5b. clip_gradients rejects negative max_grad_norm",
        lambda: train_module.clip_gradients(model, -1.0),
        ValueError,
    )
    check_raises(
        "5c. TrainingConfig rejects max_grad_norm=0",
        lambda: TrainingConfig(max_grad_norm=0.0).validate(),
        ValueError,
    )
    check_raises(
        "5d. TrainingConfig rejects max_grad_norm=inf",
        lambda: TrainingConfig(max_grad_norm=float("inf")).validate(),
        ValueError,
    )

    # --- 6-8. Integration with train() in a temp directory -------------------------
    with tempfile.TemporaryDirectory(prefix="indri_clip_test_") as tmp:
        tmp_path = Path(tmp)

        def tiny_config(name: str, **overrides) -> TrainingConfig:
            settings = dict(
                max_iters=2, eval_interval=1, eval_iters=1,
                output_checkpoint=str(tmp_path / name),
                best_checkpoint=str(tmp_path / "best.pt"),
            )
            settings.update(overrides)
            return TrainingConfig(**settings)

        # 6. Fresh tiny run: finite losses + config recorded.
        summary = train_module.train(tiny_config("fresh.pt"))
        fresh_ckpt = torch.load(
            tmp_path / "fresh.pt", map_location="cpu", weights_only=False
        )
        losses_finite = (
            summary["final_losses"] is not None
            and math.isfinite(summary["final_losses"]["train"])
            and math.isfinite(summary["final_losses"]["val"])
        )
        check(
            "6. Fresh training with clipping produces finite losses",
            losses_finite
            and fresh_ckpt["training_config"]["max_grad_norm"] == 1.0
            and summary["max_grad_norm"] == 1.0,
            f"train={summary['final_losses']['train']:.4f}, "
            f"val={summary['final_losses']['val']:.4f}, "
            f"recorded max_grad_norm="
            f"{fresh_ckpt['training_config']['max_grad_norm']}",
        )

        # 7. Tiny threshold: every step reports as clipped.
        clip_summary = train_module.train(
            tiny_config("clipped.pt", max_grad_norm=1e-9)
        )
        check(
            "7. Clipping engagement reported per interval (tiny threshold)",
            clip_summary["last_interval_grad_steps"] == 1
            and clip_summary["last_interval_clipped_steps"] == 1
            and clip_summary["last_interval_grad_norm_avg"] is not None
            and clip_summary["last_interval_grad_norm_avg"] > 1e-9,
            f"final interval: clipped "
            f"{clip_summary['last_interval_clipped_steps']}/"
            f"{clip_summary['last_interval_grad_steps']} steps, "
            f"avg pre-clip norm = "
            f"{clip_summary['last_interval_grad_norm_avg']:.4f}",
        )

        # 8. Resumed training with clipping.
        train_module.train(
            tiny_config(
                "resumed.pt", max_iters=3,
                resume_from=str(tmp_path / "fresh.pt"),
                max_grad_norm=0.5,
            )
        )
        resumed_ckpt = torch.load(
            tmp_path / "resumed.pt", map_location="cpu", weights_only=False
        )
        check(
            "8. Resumed training with clipping works and records config",
            resumed_ckpt["iteration"] == 3
            and resumed_ckpt["training_config"]["max_grad_norm"] == 0.5
            and math.isfinite(resumed_ckpt["losses"]["train"])
            and math.isfinite(resumed_ckpt["losses"]["val"]),
            f"iteration={resumed_ckpt['iteration']}, "
            f"max_grad_norm={resumed_ckpt['training_config']['max_grad_norm']}, "
            f"losses={resumed_ckpt['losses']}",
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
