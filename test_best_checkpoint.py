"""Tests for best-validation checkpoint saving in src/train.py.

Run from the project root with:
    uv run python test_best_checkpoint.py

Checks:
  1. First validation result creates a best checkpoint.
  2. A lower validation loss replaces the previous best.
  3. Equal and higher validation losses do NOT replace the best.
  4. Best checkpoint stores iteration/losses/states/vocabulary correctly.
  5. Final and periodic checkpoint behavior is unchanged (and every
     checkpoint carries the historical best metadata).
  6. Resuming preserves the historical best when no improvement occurs
     (even when resuming from the final, non-best checkpoint).
  7. A resumed run can later replace the best with a new lower loss.
  8. Older checkpoints without best metadata resume gracefully.
  9. A custom best-checkpoint path works (directories auto-created).
 10. The generation script can load the best checkpoint.
 11. Checkpoint files are intact after saving (loadable, finite, and
     no temporary files left behind by the atomic writes).
 12. best_checkpoint == final output path is rejected.

Most scenarios script estimate_loss() with predetermined validation
losses so lower/equal/higher sequences are deterministic. Everything
runs in a temporary directory; real checkpoints are never touched.
"""

import contextlib
import hashlib
import sys
import tempfile
from pathlib import Path

# Make src/ importable (train.py and generate.py are sibling modules).
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

import generate as generate_module  # noqa: E402
import train as train_module  # noqa: E402
from config import TrainingConfig  # noqa: E402

DEVICE = train_module.dataset.device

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


@contextlib.contextmanager
def scripted_estimate_loss(values: list[float]):
    """Temporarily replace train.estimate_loss with scripted losses."""
    original = train_module.estimate_loss
    remaining = iter(values)

    def fake_estimate_loss(model, config, loss_fn):
        value = next(remaining)
        return {"train": value, "val": value}

    train_module.estimate_loss = fake_estimate_loss
    try:
        yield
    finally:
        train_module.estimate_loss = original


def load_ckpt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_config(tmp: Path, name: str, **overrides) -> TrainingConfig:
    """Tiny/fast config; final + best checkpoints live inside tmp."""
    settings = dict(
        max_iters=2,
        eval_interval=1,
        eval_iters=1,
        output_checkpoint=str(tmp / name),
        best_checkpoint=str(tmp / "best.pt"),
    )
    settings.update(overrides)
    return TrainingConfig(**settings)


def main() -> int:
    print("=" * 70)
    print(f"INDRI best-checkpoint tests (device: {DEVICE})")
    print("=" * 70)

    with tempfile.TemporaryDirectory(prefix="indri_best_test_") as tmp:
        tmp_path = Path(tmp)
        best_path = tmp_path / "best.pt"

        # --- 1. First validation creates a best checkpoint ---------------------
        with scripted_estimate_loss([2.0]):
            train_module.train(make_config(tmp_path, "first.pt", max_iters=0))
        first_best = load_ckpt(best_path)
        check(
            "1. First validation result creates a best checkpoint",
            best_path.exists()
            and first_best["iteration"] == 0
            and first_best["best_iteration"] == 0
            and first_best["best_val_loss"] == 2.0,
            f"best_iteration={first_best['best_iteration']}, "
            f"best_val_loss={first_best['best_val_loss']}",
        )

        # --- 2/3. Lower replaces; equal/higher do not ------------------------------
        # Evals at iterations 0,1,2,3 with val losses 2.0, 1.5, 1.5, 1.7.
        with scripted_estimate_loss([2.0, 1.5, 1.5, 1.7]):
            summary = train_module.train(
                make_config(tmp_path, "scenario.pt", max_iters=3)
            )
        scripted_best = load_ckpt(best_path)
        check(
            "2. Lower validation loss replaces the previous best",
            scripted_best["best_iteration"] == 1
            and scripted_best["best_val_loss"] == 1.5
            and scripted_best["iteration"] == 1,
            f"best at iteration {scripted_best['best_iteration']} "
            f"(val {scripted_best['best_val_loss']}), written at "
            f"checkpoint iteration {scripted_best['iteration']}",
        )
        check(
            "3. Equal and higher losses do not replace the best",
            summary["best_val_loss"] == 1.5
            and summary["best_iteration"] == 1
            and scripted_best["best_iteration"] == 1,
            "evals at iter 2 (equal 1.5) and iter 3 (higher 1.7) kept "
            "the iteration-1 best",
        )

        # --- 4. Stored contents ---------------------------------------------------------
        required_keys = {
            "model_state_dict", "optimizer_state_dict", "iteration",
            "model_config", "training_config", "vocab", "stoi", "itos",
            "train_loss", "val_loss", "best_val_loss", "best_iteration",
        }
        tokenizer = train_module.dataset.tokenizer
        check(
            "4. Best checkpoint stores states, losses, and vocabulary",
            required_keys.issubset(scripted_best.keys())
            and scripted_best["train_loss"] == 1.5
            and scripted_best["val_loss"] == 1.5
            and len(scripted_best["model_state_dict"]) > 0
            and len(
                scripted_best["optimizer_state_dict"]["state"]
            ) > 0
            and scripted_best["vocab"] == tokenizer.vocab
            and scripted_best["stoi"] == tokenizer.stoi
            and scripted_best["itos"] == tokenizer.itos,
            f"keys ok, vocab size {len(scripted_best['vocab'])}, "
            f"optimizer states "
            f"{len(scripted_best['optimizer_state_dict']['state'])}",
        )

        # --- 5. Final/periodic behavior unchanged ---------------------------------------
        scenario_final = load_ckpt(tmp_path / "scenario.pt")
        periodic_1 = tmp_path / "indri_iter_0001.pt"
        periodic_2 = tmp_path / "indri_iter_0002.pt"
        check(
            "5. Final/periodic checkpoints unchanged and carry best metadata",
            scenario_final["iteration"] == 3
            and scenario_final["best_val_loss"] == 1.5
            and scenario_final["best_iteration"] == 1
            and periodic_1.exists()
            and periodic_2.exists(),
            f"final iteration={scenario_final['iteration']}, "
            f"periodic iter1/iter2 exist: "
            f"{periodic_1.exists()}/{periodic_2.exists()}",
        )

        # --- 6. Resume preserves historical best (no improvement) -------------------------
        # Stage A: vals 2.0, 1.0, 1.2 -> best is iteration 1 (val 1.0),
        # but the FINAL checkpoint is iteration 2 (not the best model).
        with scripted_estimate_loss([2.0, 1.0, 1.2]):
            train_module.train(make_config(tmp_path, "stage_a.pt"))
        stage_a_final = load_ckpt(tmp_path / "stage_a.pt")
        best_hash_before = sha256(best_path)

        # Resume from the FINAL checkpoint (not the best file) with
        # vals 1.8, 1.6 at iterations 2,3 — both worse than 1.0.
        with scripted_estimate_loss([1.8, 1.6]):
            resumed_summary = train_module.train(
                make_config(
                    tmp_path, "stage_a_resumed.pt", max_iters=3,
                    resume_from=str(tmp_path / "stage_a.pt"),
                )
            )
        best_after_no_improvement = load_ckpt(best_path)
        resumed_final = load_ckpt(tmp_path / "stage_a_resumed.pt")
        check(
            "6. Resume preserves historical best when nothing improves",
            stage_a_final["best_val_loss"] == 1.0
            and stage_a_final["best_iteration"] == 1
            and sha256(best_path) == best_hash_before
            and best_after_no_improvement["best_val_loss"] == 1.0
            and resumed_summary["best_val_loss"] == 1.0
            and resumed_summary["best_iteration"] == 1
            and resumed_final["best_val_loss"] == 1.0
            and resumed_final["best_iteration"] == 1,
            "best file hash unchanged; historical best (1.0 @ iter 1) "
            "carried through the resumed run's checkpoints",
        )

        # --- 7. Resumed run can produce a new best -----------------------------------------
        with scripted_estimate_loss([0.9, 0.95]):
            train_module.train(
                make_config(
                    tmp_path, "stage_a_resumed2.pt", max_iters=4,
                    resume_from=str(tmp_path / "stage_a_resumed.pt"),
                )
            )
        new_best = load_ckpt(best_path)
        check(
            "7. Resumed run replaces best on a new lower val loss",
            new_best["best_val_loss"] == 0.9
            and new_best["best_iteration"] == 3
            and new_best["iteration"] == 3,
            f"best now iteration {new_best['best_iteration']} "
            f"val {new_best['best_val_loss']}",
        )

        # --- 8. Older checkpoints without best metadata --------------------------------------
        old_ckpt = dict(stage_a_final)
        for key in ("best_val_loss", "best_iteration",
                    "train_loss", "val_loss"):
            old_ckpt.pop(key, None)
        old_path = tmp_path / "old_style.pt"
        torch.save(old_ckpt, old_path)
        old_best_path = tmp_path / "old_best.pt"
        with scripted_estimate_loss([1.9, 1.8]):
            train_module.train(
                make_config(
                    tmp_path, "old_resumed.pt", max_iters=3,
                    resume_from=str(old_path),
                    best_checkpoint=str(old_best_path),
                )
            )
        old_best = load_ckpt(old_best_path)
        check(
            "8. Older checkpoint without best metadata resumes gracefully",
            old_best["best_val_loss"] == 1.8
            and old_best["best_iteration"] == 3,
            "tracker started fresh from this run's evaluations "
            "(source losses not assumed to be the historical best)",
        )

        # --- 9. Custom best-checkpoint path -----------------------------------------------------
        custom_best = tmp_path / "custom_dir" / "my_best.pt"
        custom_summary = train_module.train(
            make_config(
                tmp_path, "custom_final.pt", max_iters=1,
                best_checkpoint=str(custom_best),
            )
        )
        custom_ckpt = load_ckpt(custom_best)
        check(
            "9. Custom best-checkpoint path works (dirs auto-created)",
            custom_best.exists()
            and custom_ckpt["iteration"] == custom_ckpt["best_iteration"]
            and custom_summary["best_checkpoint_path"]
            == str(custom_best.resolve()),
            f"best_iteration={custom_ckpt['best_iteration']}",
        )

        # --- 10. Generation can load the best checkpoint -----------------------------------------
        gen_model, gen_tokenizer, _gen_ckpt = (
            generate_module.load_model_and_tokenizer(best_path, DEVICE)
        )
        gen_state = gen_model.state_dict()
        weights_match = torch.equal(
            gen_state["token_and_position_embedding.token_embedding.weight"]
            .cpu(),
            load_ckpt(best_path)["model_state_dict"][
                "token_and_position_embedding.token_embedding.weight"
            ].cpu(),
        )
        check(
            "10. Generation script loads the best checkpoint",
            gen_tokenizer.vocab_size == 65 and weights_match,
            "tokenizer + trained weights loaded via src/generate.py",
        )

        # --- 11. Files intact, no atomic-write leftovers -------------------------------------------
        leftover_tmps = list(tmp_path.rglob("*.tmp"))
        best_reloaded = load_ckpt(best_path)
        all_finite = all(
            bool(torch.isfinite(tensor.float()).all())
            for tensor in best_reloaded["model_state_dict"].values()
        )
        check(
            "11. Checkpoints intact after saving (finite, no .tmp leftovers)",
            all_finite and leftover_tmps == [],
            f"{len(leftover_tmps)} temp files remaining",
        )

        # --- 12. best path == final output path is rejected -------------------------------------------
        check_raises(
            "12. best_checkpoint == output_checkpoint raises ValueError",
            lambda: train_module.train(make_config(
                tmp_path, "same.pt", best_checkpoint=str(tmp_path / "same.pt"))),
            ValueError,
        )

    # --- Summary --------------------------------------------------------------------------------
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
