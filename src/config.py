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
        learning_rate: AdamW learning rate.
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
    """

    # Data / batching (must match src/dataset.py constants)
    batch_size: int = 64
    block_size: int = 128

    # Training loop
    max_iters: int = 3000
    learning_rate: float = 0.0003  # 3e-4, AdamW default-ish for GPTs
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
