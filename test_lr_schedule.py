"""Tests for the warmup -> cosine-decay LR schedule in src/train.py.

Run from the project root with:
    uv run python test_lr_schedule.py

Checks:
  1. LR increases linearly during warmup.
  2. LR reaches the base LR at the end of warmup.
  3. LR decreases during cosine decay.
  4. LR never goes below the configured minimum (or above the base).
  5. The final iteration uses exactly the minimum LR.
  6. Resume position: iteration 3000 of a 10000 target uses the
     schedule value for iteration 3000 — not a restarted schedule.
  7. Small iteration counts are handled safely (warmup capped at the
     total; no division by zero).
  8. Invalid schedule configurations raise clear errors.
  9. Integration: a fresh tiny training run applies the schedule
     (checkpoint records base/min/warmup/current LR consistently).
 10. Integration: resuming applies the schedule at the ABSOLUTE
     iteration (optimizer LR after the run equals the scheduled value
     for its last step, not a restarted warmup value).
 11. Existing resumable-training behavior still works end-to-end via
     the public train() API (fresh 2 steps -> resume to 4).

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import math
import sys
import tempfile
from pathlib import Path

# Make src/ importable (train.py imports its sibling modules).
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

import train as train_module  # noqa: E402
from config import TrainingConfig  # noqa: E402

BASE_LR = 0.0003
MIN_LR = 0.00003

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


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)


def main() -> int:
    print("=" * 70)
    print("INDRI LR schedule tests (warmup -> cosine decay)")
    print("=" * 70)

    config = TrainingConfig(
        learning_rate=BASE_LR, min_learning_rate=MIN_LR,
        warmup_fraction=0.05,
    )
    get_lr = train_module.get_learning_rate
    total = 10000
    warmup = train_module.calculate_warmup_iterations(total, config)

    # --- Expected reference values for total=10000, warmup=500 ---------------
    lr0 = get_lr(0, config, total)
    lr_mid_warmup = get_lr(250, config, total)
    lr_last_warmup = get_lr(warmup - 1, config, total)
    lr_at_warmup_end = get_lr(warmup, config, total)
    lr_decay_early = get_lr(2000, config, total)
    lr_decay_mid = get_lr(5000, config, total)
    lr_last_step = get_lr(total - 1, config, total)
    lr_final = get_lr(total, config, total)

    # --- 1. Increases during warmup --------------------------------------------
    check(
        "1. LR increases during warmup",
        warmup == 500 and lr0 < lr_mid_warmup < lr_last_warmup,
        f"warmup={warmup} iters; lr(0)={lr0:.2e} < lr(250)="
        f"{lr_mid_warmup:.2e} < lr(499)={lr_last_warmup:.2e}",
    )

    # --- 2. Reaches base at end of warmup ----------------------------------------
    check(
        "2. LR reaches base LR at the end of warmup",
        close(lr_last_warmup, BASE_LR) and close(lr_at_warmup_end, BASE_LR),
        f"lr(499)={lr_last_warmup:.6f}, lr(500)={lr_at_warmup_end:.6f}, "
        f"base={BASE_LR}",
    )

    # --- 3. Decreases during cosine decay -----------------------------------------
    check(
        "3. LR decreases during cosine decay",
        lr_at_warmup_end > lr_decay_early > lr_decay_mid > lr_last_step,
        f"lr(500)={lr_at_warmup_end:.2e} > lr(2000)="
        f"{lr_decay_early:.2e} > lr(5000)={lr_decay_mid:.2e} > "
        f"lr(9999)={lr_last_step:.2e}",
    )

    # --- 4. Never below minimum (nor above base) -----------------------------------
    all_lrs = [get_lr(it, config, total) for it in range(total + 1)]
    check(
        "4. LR stays within [min_lr, base_lr] for every iteration",
        min(all_lrs) >= MIN_LR and max(all_lrs) <= BASE_LR,
        f"observed range [{min(all_lrs):.2e}, {max(all_lrs):.2e}]",
    )

    # --- 5. Final iteration uses the minimum ---------------------------------------
    check(
        "5. Final iteration uses exactly the minimum LR",
        close(lr_final, MIN_LR),
        f"lr(10000)={lr_final:.6f}, min={MIN_LR}",
    )

    # --- 6. Resume position uses absolute iteration --------------------------------
    lr_3000 = get_lr(3000, config, 10000)
    # Independent expected value from the formula:
    # progress = (3000-500)/(10000-500), cosine decay from base to floor.
    progress = (3000 - 500) / (10000 - 500)
    expected_3000 = MIN_LR + (BASE_LR - MIN_LR) * 0.5 * (
        1 + math.cos(math.pi * progress)
    )
    check(
        "6. Iteration 3000 (target 10000) uses schedule position 3000",
        close(lr_3000, expected_3000)
        and lr_3000 < BASE_LR          # not a restarted warmup (would be <<)
        and lr_3000 > MIN_LR
        and not close(lr_3000, lr0),   # definitely not iteration 0's LR
        f"lr(3000)={lr_3000:.6f} (expected {expected_3000:.6f}), "
        f"vs lr(0)={lr0:.2e}",
    )

    # --- 7. Small iteration counts ---------------------------------------------------
    small_ok = True
    details = []
    for small_total in (1, 2, 4, 20):
        w = train_module.calculate_warmup_iterations(small_total, config)
        vals = [get_lr(it, config, small_total)
                for it in range(small_total + 1)]
        ok = (
            0 < w <= small_total
            and all(MIN_LR <= v <= BASE_LR for v in vals)
            and close(vals[-1], MIN_LR)
        )
        small_ok = small_ok and ok
        details.append(f"T={small_total}: W={w}, lr_final={vals[-1]:.2e}")
    # Degenerate cases must not crash/divide by zero.
    zero_total_lr = get_lr(0, config, 0)
    no_warmup = TrainingConfig(
        learning_rate=BASE_LR, min_learning_rate=MIN_LR, warmup_fraction=0.0
    )
    no_warmup_ok = (
        train_module.calculate_warmup_iterations(100, no_warmup) == 0
        and close(get_lr(0, no_warmup, 100), BASE_LR)
    )
    check(
        "7. Small totals handled safely (warmup capped, no div-by-zero)",
        small_ok and close(zero_total_lr, MIN_LR) and no_warmup_ok,
        "; ".join(details) + f"; T=0 -> {zero_total_lr:.2e}",
    )

    # --- 8. Invalid configurations ------------------------------------------------------
    check_raises(
        "8a. min_learning_rate > base raises ValueError",
        lambda: TrainingConfig(min_learning_rate=0.001).validate(),
        ValueError,
    )
    check_raises(
        "8b. min_learning_rate <= 0 raises ValueError",
        lambda: TrainingConfig(min_learning_rate=0.0).validate(),
        ValueError,
    )
    check_raises(
        "8c. warmup_fraction >= 1 raises ValueError",
        lambda: TrainingConfig(warmup_fraction=1.0).validate(),
        ValueError,
    )
    check_raises(
        "8d. warmup_fraction < 0 raises ValueError",
        lambda: TrainingConfig(warmup_fraction=-0.1).validate(),
        ValueError,
    )
    check_raises(
        "8e. Negative iteration raises ValueError",
        lambda: get_lr(-1, config, total),
        ValueError,
    )

    # --- 9-11. Integration with train() ---------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="indri_lr_test_") as tmp:
        tmp_path = Path(tmp)

        def tiny_config(name: str, **overrides) -> TrainingConfig:
            settings = dict(
                max_iters=4, eval_interval=1, eval_iters=1,
                output_checkpoint=str(tmp_path / name),
                best_checkpoint=str(tmp_path / "best.pt"),
            )
            settings.update(overrides)
            return TrainingConfig(**settings)

        # 9. Fresh tiny run: schedule recorded + applied.
        summary = train_module.train(tiny_config("fresh.pt"))
        fresh_ckpt = torch.load(
            tmp_path / "fresh.pt", map_location="cpu", weights_only=False
        )
        fresh_training_cfg = fresh_ckpt["training_config"]
        # Last training step is iteration 3 (target=4, warmup=1).
        expected_last_lr = get_lr(3, TrainingConfig(), 4)
        fresh_lr_in_ckpt = fresh_ckpt["optimizer_state_dict"][
            "param_groups"
        ][0]["lr"]
        check(
            "9. Fresh run applies schedule and records it in checkpoint",
            fresh_training_cfg["learning_rate"] == BASE_LR
            and fresh_training_cfg["min_learning_rate"] == MIN_LR
            and fresh_training_cfg["warmup_fraction"] == 0.05
            and fresh_training_cfg["warmup_iterations"] == 1
            and close(fresh_lr_in_ckpt, expected_last_lr)
            and summary["warmup_iterations"] == 1
            and close(summary["final_learning_rate"], MIN_LR),
            f"optimizer LR saved = {fresh_lr_in_ckpt:.2e} "
            f"(expected scheduled {expected_last_lr:.2e}), "
            f"base recorded = {fresh_training_cfg['learning_rate']}",
        )

        # 10. Resume applies schedule at absolute iteration, not restart.
        # Fresh target=2 checkpoint, resumed to 4: steps at iterations
        # 2 and 3 use get_lr(2,total=4), get_lr(3,total=4). A restarted
        # schedule would instead use get_lr(0..1) of a fresh run.
        train_module.train(tiny_config("stage1.pt", max_iters=2))
        train_module.train(
            tiny_config(
                "stage2.pt", max_iters=4,
                resume_from=str(tmp_path / "stage1.pt"),
            )
        )
        resumed_ckpt = torch.load(
            tmp_path / "stage2.pt", map_location="cpu", weights_only=False
        )
        resumed_opt_lr = resumed_ckpt["optimizer_state_dict"][
            "param_groups"
        ][0]["lr"]
        expected_absolute = get_lr(3, TrainingConfig(), 4)
        restarted_value = get_lr(1, TrainingConfig(), 4)
        check(
            "10. Resume uses absolute-iteration schedule (no restart)",
            close(resumed_opt_lr, expected_absolute)
            and not close(resumed_opt_lr, restarted_value),
            f"optimizer LR={resumed_opt_lr:.2e} (absolute iter 3), "
            f"restarted schedule would give {restarted_value:.2e}",
        )

        # 11. Public train() resume path still works end-to-end.
        step_counts = {
            float(v["step"]) if not torch.is_tensor(v["step"])
            else float(v["step"].item())
            for v in resumed_ckpt["optimizer_state_dict"]["state"].values()
            if "step" in v
        }
        check(
            "11. Resume still restores optimizer state end-to-end",
            resumed_ckpt["iteration"] == 4 and step_counts == {4.0},
            f"iteration={resumed_ckpt['iteration']}, "
            f"AdamW step counts={step_counts}",
        )

    # --- Summary ---------------------------------------------------------------------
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
