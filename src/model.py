"""Complete INDRI language model (GPT-style, decoder-only).

This module only *connects* components that already exist and have
been tested individually — nothing is reimplemented here:

    token IDs (B, T)
        -> TokenAndPositionEmbedding        (src/embedding.py)
        -> TransformerBlock x num_layers    (src/transformer_block.py,
                                             each containing the existing
                                             causal MultiHeadSelfAttention
                                             from src/attention.py)
        -> final LayerNorm
        -> Linear(embedding_dim -> vocab_size)   [the "LM head"]
        -> logits (B, T, vocab_size)

The output is **logits**: one raw score per vocabulary character at
every position. There is deliberately NO softmax in ``forward`` —
during training, ``nn.CrossEntropyLoss`` expects raw logits and
applies log-softmax internally. Code that needs probabilities later
(generation) will apply softmax explicitly at that point.

Default configuration (the INDRI v1 settings):

    vocab_size=65, embedding_dim=128, block_size=128,
    num_heads=4, num_layers=4, dropout=0.1
"""

import torch
import torch.nn as nn

# Reuse the existing, tested components from sibling modules in src/.
# (Fallback import keeps this working if src/ is used as a package.)
try:
    from embedding import TokenAndPositionEmbedding
    from transformer_block import TransformerBlock
except ImportError:  # pragma: no cover - fallback for package-style imports
    from src.embedding import TokenAndPositionEmbedding
    from src.transformer_block import TransformerBlock


class IndriGPT(nn.Module):
    """GPT-style decoder-only language model for INDRI.

    Args:
        vocab_size: Number of possible token IDs / output characters
            (65 for Tiny Shakespeare, from the tokenizer).
        embedding_dim: Size of the vector representation flowing
            through the model (128).
        block_size: Maximum sequence length (128 positions).
        num_heads: Attention heads per TransformerBlock (4).
        num_layers: Number of stacked TransformerBlocks (4).
        dropout: Dropout probability inside attention and
            feed-forward sublayers (0.1); active only in train mode.

    Attributes:
        token_and_position_embedding: ``TokenAndPositionEmbedding``
            converting token IDs (B, T) to vectors (B, T, embedding_dim).
        transformer_blocks: ``nn.ModuleList`` of ``num_layers``
            ``TransformerBlock`` modules, applied in order. Each
            preserves the (B, T, embedding_dim) shape.
        final_layer_norm: ``nn.LayerNorm(embedding_dim)`` applied
            after the last block.
        output_projection: ``nn.Linear(embedding_dim, vocab_size)``,
            the language-model head producing per-position logits
            over the whole vocabulary.
    """

    def __init__(
        self,
        vocab_size: int = 65,
        embedding_dim: int = 128,
        block_size: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # --- Validate configuration (fail early, with clear messages) -----
        for name, value in (
            ("vocab_size", vocab_size),
            ("embedding_dim", embedding_dim),
            ("block_size", block_size),
            ("num_heads", num_heads),
            ("num_layers", num_layers),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads}) so attention can split it "
                f"evenly across heads."
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in the range [0.0, 1.0), got {dropout}."
            )

        # Store configuration; forward() and later code may inspect it.
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.block_size = block_size
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

        # --- 1. Token + positional embeddings ------------------------------
        # (B, T) token IDs -> (B, T, embedding_dim) vectors.
        self.token_and_position_embedding = TokenAndPositionEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            block_size=block_size,
        )

        # --- 2. Stack of TransformerBlocks ---------------------------------
        # nn.ModuleList registers every block's parameters with this
        # module (so .parameters(), .to(device), state_dict() etc. see
        # all of them) while keeping them in an ordered list we can
        # loop over in forward().
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    block_size=block_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # --- 3. Final LayerNorm ---------------------------------------------
        # One last normalization of the stacked blocks' output before
        # the logits projection (the blocks themselves are pre-LN, so
        # their output stream is the un-normalized residual stream).
        self.final_layer_norm = nn.LayerNorm(embedding_dim)

        # --- 4. Output projection ("LM head") --------------------------------
        # (B, T, embedding_dim) -> (B, T, vocab_size): one raw score
        # ("logit") per character at every position.
        self.output_projection = nn.Linear(embedding_dim, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Run the full model.

        Args:
            token_ids: Long tensor of shape
                ``(batch_size, sequence_length)`` with values in
                ``[0, vocab_size)``, e.g. straight from
                ``dataset.get_batch("train")``. Must be on the same
                device as this module (``model.to(device)``).

        Returns:
            Logits tensor of shape
            ``(batch_size, sequence_length, vocab_size)`` — for the
            default config and a full batch: ``(64, 128, 65)``.
            ``logits[b, t]`` is the model's raw score vector for the
            *next* character after position ``t``. No softmax is
            applied (the training loss handles raw logits).

        Raises:
            ValueError: If ``token_ids`` is not 2-D, or the sequence
                length exceeds ``block_size``.
        """
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected token_ids with shape "
                f"(batch_size, sequence_length), got shape "
                f"{tuple(token_ids.shape)} ({token_ids.ndim}-D)."
            )
        sequence_length = token_ids.shape[1]
        if sequence_length > self.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block_size "
                f"{self.block_size}: this model supports at most "
                f"{self.block_size} positions (its positional "
                f"embeddings and attention are built for that length). "
                f"Shorten the input or increase block_size."
            )

        # 1. IDs -> vectors: (B, T) -> (B, T, embedding_dim)
        x = self.token_and_position_embedding(token_ids)

        # 2. Through each TransformerBlock in order; every block
        #    preserves the (B, T, embedding_dim) shape.
        for block in self.transformer_blocks:
            x = block(x)

        # 3. Final normalization: (B, T, embedding_dim) unchanged shape.
        x = self.final_layer_norm(x)

        # 4. LM head: (B, T, embedding_dim) -> (B, T, vocab_size) logits.
        logits = self.output_projection(x)
        return logits

    def count_trainable_parameters(self) -> int:
        """Return the number of trainable parameters in the model.

        Sums the number of elements of every parameter tensor with
        ``requires_grad=True`` (which, currently, is all of them).
        """
        return sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )


if __name__ == "__main__":
    # Quick manual demo: uv run python src/model.py
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = IndriGPT().to(device)
    model.eval()

    demo_ids = torch.randint(
        low=0, high=model.vocab_size, size=(64, 128),
        dtype=torch.long, device=device,
    )
    with torch.no_grad():
        demo_logits = model(demo_ids)

    print(f"Device: {device}")
    print(f"Config: vocab_size={model.vocab_size}, "
          f"embedding_dim={model.embedding_dim}, "
          f"block_size={model.block_size}, num_heads={model.num_heads}, "
          f"num_layers={model.num_layers}, dropout={model.dropout}")
    print(f"Input token IDs shape: {tuple(demo_ids.shape)}")
    print(f"Output logits shape:   {tuple(demo_logits.shape)}")
    print(f"Output dtype: {demo_logits.dtype}")
    print(f"Trainable parameters: {model.count_trainable_parameters():,}")
