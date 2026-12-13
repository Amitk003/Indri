"""Centralized training configuration for INDRI.

Keeping every training/model hyperparameter in one small dataclass
means there is exactly one place to tweak settings, and the same
values can be saved inside checkpoints so a trained model can later
be reconstructed exactly (for generation) without guessing.

Notes on duplication: ``src/dataset.py`` already defines its own
``batch_size``/``block_size`` constants (used by its ``get_batch``).
The defaults here intentionally match them (64 / 128), and
``src/train.py`` verifies at startup that they still agree, so an
edited config can never silently mismatch the actual batches.
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """All settings needed to build and train the INDRI model.

    Attributes:
        batch_size / block_size: Sequences per batch and tokens per
            sequence. Must match ``dataset.batch_size`` /
            ``dataset.block_size`` (validated in train.py).
        max_iters: Number of optimizer steps (training iterations).
        learning_rate: AdamW BASE (peak) learning rate for the
            warmup -> cosine-decay schedule (see src/train.py
            get_learning_rate). The actual LR at any iteration is
            computed from this base value; the saved
            training_config["learning_rate"] is this base, not the
            transient scheduled value.
        min_learning_rate: Floor of the cosine decay (default 3e-5,
            i.e. 10% of the default base LR). Must be <= learning_rate.
        warmup_fraction: Fraction of the total target iterations used
            for linear warmup (default 0.05 = 5%). The warmup length in
            iterations is derived per run as
            max(1, int(total * warmup_fraction)) capped at total, so
            very short runs still behave sensibly.
        max_grad_norm: Global gradient-norm clipping threshold
            (default 1.0). After backward() and before optimizer.step(),
            all parameter gradients are scaled down proportionally if
            their combined (global) norm exceeds this value. Must be
            positive and finite.
        eval_interval: Evaluate (and save a periodic checkpoint)
            every this many iterations. Iteration 0 and the final
            iteration are always evaluated too.
        eval_iters: Number of batches averaged per split when
            estimating train/validation loss.
        num_layers / num_heads / embedding_dim / dropout: Model size,
            passed through to ``IndriGPT``.
        seed: Random seed for reproducible runs (model init and
            batch sampling).
        vocab_size: Filled in automatically from the tokenizer at
            training time (65 for Tiny Shakespeare). Leave as None.
        resume_from: Optional checkpoint path to resume training
            from. None (default) = fresh training from random init.
        additional_iters: Optional number of NEW iterations to run
            when resuming (target = resumed iteration + this). Mutually
            exclusive with an explicit max_iters on the CLI; when set,
            max_iters is computed as the total target in train.py.
        output_checkpoint: Optional final-checkpoint output path.
            Defaults to checkpoints/indri_final.pt for fresh runs and
            checkpoints/indri_resumed_final.pt for resumed runs, so a
            resumed run never overwrites its source checkpoint.
        best_checkpoint: Optional best-validation checkpoint output
            path. Defaults to checkpoints/indri_best.pt. This file is
            rewritten only when an evaluation achieves a strictly
            lower validation loss than every previous evaluation.
        learning_rate_explicit: Internal flag set by the CLI parser
            when --learning_rate was passed explicitly. On resume the
            checkpoint's optimizer LR is preserved unless this is True.
    """

    # Data / batching (must match src/dataset.py constants)
    batch_size: int = 64
    block_size: int = 128

    # Training loop
    max_iters: int = 3000
    learning_rate: float = 0.0003  # base/peak LR for the schedule
    min_learning_rate: float = 0.00003  # cosine-decay floor (base / 10)
    warmup_fraction: float = 0.05  # linear warmup over first 5% of steps
    max_grad_norm: float = 1.0  # global gradient clipping threshold
    eval_interval: int = 300
    eval_iters: int = 50
    seed: int = 42

    # Model architecture (IndriGPT defaults)
    num_layers: int = 4
    num_heads: int = 4
    embedding_dim: int = 128
    dropout: float = 0.1

    # Set from the tokenizer in train.py (never hard-code it there)
    vocab_size: int | None = None

    # Resumable training (all optional; None = fresh training)
    resume_from: str | None = None
    additional_iters: int | None = None
    output_checkpoint: str | None = None
    best_checkpoint: str | None = None
    learning_rate_explicit: bool = False

    def validate(self) -> None:
        """Raise ValueError if any setting is unusable.

        Called by train.py before anything is built, so a typo in
        this file fails fast with a clear message instead of halfway
        through training.
        """
        checks = (
            ("batch_size", self.batch_size, self.batch_size > 0),
            ("block_size", self.block_size, self.block_size > 0),
            ("max_iters", self.max_iters, self.max_iters >= 0),
            ("learning_rate", self.learning_rate, self.learning_rate > 0),
            ("eval_interval", self.eval_interval, self.eval_interval > 0),
            ("eval_iters", self.eval_iters, self.eval_iters > 0),
            (
                "max_grad_norm", self.max_grad_norm,
                0 < self.max_grad_norm < float("inf"),
            ),
            ("num_layers", self.num_layers, self.num_layers > 0),
            ("num_heads", self.num_heads, self.num_heads > 0),
            ("embedding_dim", self.embedding_dim, self.embedding_dim > 0),
        )
        for name, value, is_valid in checks:
            if not is_valid:
                raise ValueError(f"{name} has invalid value: {value!r}.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible "
                f"by num_heads ({self.num_heads})."
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                f"dropout must be in [0.0, 1.0), got {self.dropout}."
            )
        if self.min_learning_rate <= 0:
            raise ValueError(
                f"min_learning_rate must be positive, got "
                f"{self.min_learning_rate}."
            )
        if self.min_learning_rate > self.learning_rate:
            raise ValueError(
                f"min_learning_rate ({self.min_learning_rate}) must be "
                f"<= learning_rate/base ({self.learning_rate}): the "
                f"cosine decay goes from the base down to the minimum."
            )
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError(
                f"warmup_fraction must be in [0.0, 1.0), got "
                f"{self.warmup_fraction} (0 = no warmup; 1 would leave "
                f"no steps for cosine decay)."
            )
        if self.additional_iters is not None and self.additional_iters <= 0:
            raise ValueError(
                f"additional_iters must be positive when set, got "
                f"{self.additional_iters}."
            )
        if self.additional_iters is not None and not self.resume_from:
            raise ValueError(
                "additional_iters is only meaningful when resuming "
                "(--resume): for a fresh run use max_iters as the "
                "total iteration target."
            )
        if self.resume_from is not None and not str(self.resume_from).strip():
            raise ValueError("resume_from must be a non-empty path when set.")
        if (
            self.output_checkpoint is not None
            and not str(self.output_checkpoint).strip()
        ):
            raise ValueError(
                "output_checkpoint must be a non-empty path when set."
            )
        if (
            self.best_checkpoint is not None
            and not str(self.best_checkpoint).strip()
        ):
            raise ValueError(
                "best_checkpoint must be a non-empty path when set."
            )

    def model_config_dict(self) -> dict:
        """Return only the fields IndriGPT's constructor needs.

        Used both to build the model and to store its configuration
        inside checkpoints, guaranteeing they always agree.
        """
        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "block_size": self.block_size,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }
