"""Tests for resumable training in src/train.py.

Run from the project root with:
    uv run python test_train_resume.py

Strategy: train tiny runs (2-4 iterations, in a temporary directory —
the real checkpoints/ directory is never touched) and verify:
  1. A fresh tiny run saves a checkpoint at its target iteration.
  2. Resuming continues from the saved iteration to a new TOTAL
     target (summary/checkpoint iteration numbering is absolute).
  3. Optimizer state is truly restored (AdamW step counters reach the
     total step count; moments are non-zero).
  4. The source checkpoint is protected (hash unchanged, backup file
     created, separate resumed output).
  5. Vocabulary mappings are preserved exactly across resume.
  6. Checkpoint learning rate is preserved on resume; an explicit
     --learning_rate overrides it.
  7. Error cases fail clearly and train nothing: missing file,
     missing optimizer state, incompatible architecture, mismatched
     tokenizer mappings, target <= resumed iteration, output path ==
     resume source, --additional_iters without --resume, and
     --max_iters + --additional_iters together on the CLI.
  8. With RNG-state restore, an interrupted run (2 steps, resume to 4)
     matches an uninterrupted 4-step run.

Each check prints PASS or FAIL; the script exits non-zero if any fail.
"""

import contextlib
import hashlib
import io
import sys
import tempfile
from pathlib import Path

# Make src/ importable (train.py imports its sibling modules).
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ckpt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def make_config(tmp: Path, name: str, **overrides) -> TrainingConfig:
    """Small/fast config writing its final checkpoint into tmp/name."""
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
    print("INDRI resumable-training tests")
    print("=" * 70)

    with tempfile.TemporaryDirectory(prefix="indri_resume_test_") as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.pt"
        resumed = tmp_path / "resumed.pt"

        # --- 1. Fresh tiny run -------------------------------------------------
        fresh_summary = train_module.train(make_config(tmp_path, "source.pt"))
        source_ckpt = load_ckpt(source)
        check(
            "1. Fresh run saves checkpoint at its target iteration",
            source.exists()
            and source_ckpt["iteration"] == 2
            and fresh_summary["start_iteration"] == 0
            and fresh_summary["target_iteration"] == 2
            and fresh_summary["additional_iterations"] == 2,
            f"iteration={source_ckpt['iteration']}, "
            f"summary start/target/additional="
            f"{fresh_summary['start_iteration']}/"
            f"{fresh_summary['target_iteration']}/"
            f"{fresh_summary['additional_iterations']}",
        )
        source_hash_before = sha256(source)

        # --- 2. Resume round-trip ----------------------------------------------
        resume_summary = train_module.train(
            make_config(
                tmp_path, "resumed.pt",
                max_iters=4, resume_from=str(source),
            )
        )
        resumed_ckpt = load_ckpt(resumed)
        weights_moved = not torch.equal(
            source_ckpt["model_state_dict"][
                "token_and_position_embedding.token_embedding.weight"
            ],
            resumed_ckpt["model_state_dict"][
                "token_and_position_embedding.token_embedding.weight"
            ],
        )
        check(
            "2. Resume continues to TOTAL target with absolute numbering",
            resumed.exists()
            and resumed_ckpt["iteration"] == 4
            and resume_summary["start_iteration"] == 2
            and resume_summary["target_iteration"] == 4
            and resume_summary["additional_iterations"] == 2
            and weights_moved,
            f"iteration={resumed_ckpt['iteration']} (2 new steps), "
            f"weights changed from source: {weights_moved}",
        )

        # --- 3. Optimizer state restored -----------------------------------------
        opt_state = resumed_ckpt["optimizer_state_dict"]["state"]
        step_counts = {
            float(v["step"]) if not torch.is_tensor(v["step"])
            else float(v["step"].item())
            for v in opt_state.values() if "step" in v
        }
        any_moment_nonzero = any(
            "exp_avg" in v and float(v["exp_avg"].abs().sum()) > 0.0
            for v in opt_state.values()
        )
        check(
            "3. Optimizer restored (step counters at total, moments live)",
            len(opt_state) > 0 and step_counts == {4.0} and any_moment_nonzero,
            f"{len(opt_state)} param states, step counts={step_counts}, "
            f"exp_avg non-zero: {any_moment_nonzero}",
        )

        # --- 4. Source protection ---------------------------------------------------
        backup = tmp_path / "source_backup_iter2.pt"
        check(
            "4. Source checkpoint protected (hash unchanged, backup made)",
            sha256(source) == source_hash_before
            and backup.exists()
            and resumed_ckpt["iteration"] == 4,
            f"backup={backup.name}, output={resumed.name} (separate file)",
        )

        # --- 5. Vocabulary preserved --------------------------------------------------
        check(
            "5. Vocabulary mappings preserved exactly across resume",
            resumed_ckpt["vocab"] == source_ckpt["vocab"]
            and resumed_ckpt["stoi"] == source_ckpt["stoi"]
            and resumed_ckpt["itos"] == source_ckpt["itos"],
            f"vocab size {len(resumed_ckpt['vocab'])}",
        )

        # --- 6. Learning-rate preservation / override ----------------------------------
        lr_source = tmp_path / "lr_source.pt"
        train_module.train(
            make_config(tmp_path, "lr_source.pt", learning_rate=0.001)
        )
        lr_preserved_out = tmp_path / "lr_preserved.pt"
        train_module.train(
            make_config(
                tmp_path, "lr_preserved.pt",
                max_iters=3, resume_from=str(lr_source),
            )
        )
        preserved_ckpt = load_ckpt(lr_preserved_out)
        preserved_lr = preserved_ckpt["optimizer_state_dict"][
            "param_groups"
        ][0]["lr"]
        preserved_base = preserved_ckpt["training_config"]["learning_rate"]

        lr_override_out = tmp_path / "lr_override.pt"
        train_module.train(
            make_config(
                tmp_path, "lr_override.pt",
                max_iters=3, resume_from=str(lr_source),
                learning_rate=0.0003, learning_rate_explicit=True,
            )
        )
        override_ckpt = load_ckpt(lr_override_out)
        override_lr = override_ckpt["optimizer_state_dict"][
            "param_groups"
        ][0]["lr"]
        override_base = override_ckpt["training_config"]["learning_rate"]
        # Under the LR schedule the optimizer's live LR after the last
        # resumed step (iteration 2 of target 3, the cosine midpoint)
        # is the scheduled value for that iteration — while the BASE
        # learning rate is what must be preserved/overridden.
        expected_preserved = train_module.get_learning_rate(
            2, TrainingConfig(learning_rate=0.001), 3
        )
        expected_override = train_module.get_learning_rate(
            2, TrainingConfig(learning_rate=0.0003), 3
        )
        check(
            "6. Checkpoint BASE LR preserved; explicit LR overrides it",
            preserved_base == 0.001
            and override_base == 0.0003
            and abs(preserved_lr - expected_preserved) < 1e-12
            and abs(override_lr - expected_override) < 1e-12,
            f"base preserved={preserved_base} (live scheduled LR "
            f"{preserved_lr:.6f}), base overridden={override_base} "
            f"(live {override_lr:.6f})",
        )

        # --- 7. Error cases --------------------------------------------------------------
        check_raises(
            "7a. Missing resume file raises FileNotFoundError",
            lambda: train_module.train(make_config(
                tmp_path, "x.pt", resume_from=str(tmp_path / "nope.pt"))),
            FileNotFoundError,
        )

        broken = dict(source_ckpt)
        broken.pop("optimizer_state_dict")
        broken_path = tmp_path / "broken_no_optimizer.pt"
        torch.save(broken, broken_path)
        check_raises(
            "7b. Missing optimizer_state_dict is a hard error",
            lambda: train_module.train(make_config(
                tmp_path, "x.pt", resume_from=str(broken_path),
                max_iters=4)),
            ValueError,
        )

        broken_arch = dict(source_ckpt)
        broken_arch["model_config"] = dict(source_ckpt["model_config"])
        broken_arch["model_config"]["num_layers"] = 5
        arch_path = tmp_path / "broken_arch.pt"
        torch.save(broken_arch, arch_path)
        check_raises(
            "7c. Incompatible architecture raises ValueError",
            lambda: train_module.train(make_config(
                tmp_path, "x.pt", resume_from=str(arch_path),
                max_iters=4)),
            ValueError,
        )

        broken_vocab = dict(source_ckpt)
        swapped_stoi = dict(source_ckpt["stoi"])
        first, second = swapped_stoi.popitem(), swapped_stoi.popitem()
        swapped_stoi[first[0]], swapped_stoi[second[0]] = second[1], first[1]
        broken_vocab["stoi"] = swapped_stoi
        vocab_path = tmp_path / "broken_vocab.pt"
        torch.save(broken_vocab, vocab_path)
        check_raises(
            "7d. Mismatched stoi mapping raises ValueError",
            lambda: train_module.train(make_config(
                tmp_path, "x.pt", resume_from=str(vocab_path),
                max_iters=4)),
            ValueError,
        )

        check_raises(
            "7e. Target <= resumed iteration raises ValueError",
            lambda: train_module.train(make_config(
                tmp_path, "x.pt", resume_from=str(source), max_iters=2)),
            ValueError,
        )

        check_raises(
            "7f. Output path == resume source raises ValueError",
            lambda: train_module.train(make_config(
                tmp_path, "source.pt", resume_from=str(source),
                max_iters=4)),
            ValueError,
        )

        check_raises(
            "7g. --additional_iters without --resume raises ValueError",
            lambda: train_module.train(make_config(
                tmp_path, "x.pt", additional_iters=2)),
            ValueError,
        )

        def both_target_flags() -> None:
            old_argv = sys.argv
            sys.argv = ["train", "--max_iters", "5",
                        "--additional_iters", "2"]
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    train_module.parse_args()
            finally:
                sys.argv = old_argv

        check_raises(
            "7h. --max_iters + --additional_iters together is a CLI error",
            both_target_flags,
            SystemExit,
        )

        # --- 8. RNG-exact interrupted vs uninterrupted ---------------------------------
        uninterrupted_path = tmp_path / "uninterrupted.pt"
        train_module.train(
            make_config(tmp_path, "uninterrupted.pt", max_iters=4)
        )
        uninterrupted = load_ckpt(uninterrupted_path)["model_state_dict"]
        rng_resumed = resumed_ckpt["model_state_dict"]
        all_close = all(
            torch.allclose(
                uninterrupted[key].float(), rng_resumed[key].float(),
                atol=1e-6, rtol=1e-5,
            )
            for key in uninterrupted
        )
        check(
            "8. Interrupted run (2 + resume to 4) matches uninterrupted 4",
            all_close,
            "all tensors within atol=1e-6 (requires RNG-state restore)",
        )

    # --- Summary -------------------------------------------------------------------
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
