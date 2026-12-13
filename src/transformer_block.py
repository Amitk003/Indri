"""One complete Transformer block for INDRI (pre-LayerNorm architecture).

A Transformer block is the repeating unit of the model. Stacking several
of them (in a later component) gives the model its depth. Each block has
two sublayers, and each sublayer follows the same pattern:

    output = input + sublayer(LayerNorm(input))   # residual connection

  1. **Attention sublayer** — ``MultiHeadSelfAttention`` (from
     ``src/attention.py``, reused unchanged) lets every position gather
     information from earlier positions. This is where tokens
     *communicate with each other*.
  2. **Feed-forward sublayer** — ``FeedForward`` (defined below) then
     processes each position's vector *independently*, expanding it to a
     wider representation, applying a non-linearity, and projecting it
     back. This is where each token's information gets *transformed*.

Why LayerNorm *before* each sublayer ("pre-LN")? Normalizing the input
keeps activations at a stable scale, which makes training deep stacks
of blocks much easier and more reliable. The residual (skip) connection
around each sublayer lets information — and gradients — flow straight
through the block, so a block only has to learn the *correction* it
adds on top of its input.

Shapes never change inside a block: input ``(batch, seq_len, 128)``
goes in, and output ``(batch, seq_len, 128)`` comes out. That is what
allows us to stack many blocks later.
"""

import torch
import torch.nn as nn

# Reuse the existing attention module exactly as implemented in
# src/attention.py. It is a sibling module, so import it the same way
# working with the other src/ modules (with a package-style fallback).
try:
    from attention import MultiHeadSelfAttention
except ImportError:  # pragma: no cover - fallback for package-style imports
    from src.attention import MultiHeadSelfAttention


class FeedForward(nn.Module):
    """Position-wise feed-forward network: 128 -> 512 -> 128.

    Applied independently to every token vector in the sequence (the
    batch and sequence dimensions are untouched; only the last,
    embedding dimension is transformed):

        (B, T, 128) --Linear--> (B, T, 512) --GELU-->
        (B, T, 512) --Linear--> (B, T, 128) --Dropout--> (B, T, 128)
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        expansion_factor: int = 4,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Hidden width: normally expansion_factor * embedding_dim
        # (4 * 128 = 512). It may be given explicitly, but then it must
        # agree with the expansion factor.
        derived_hidden_dim = embedding_dim * expansion_factor
        if hidden_dim is None:
            hidden_dim = derived_hidden_dim
        elif hidden_dim != derived_hidden_dim:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must equal embedding_dim * "
                f"expansion_factor ({embedding_dim} * {expansion_factor} "
                f"= {derived_hidden_dim})."
            )
        if expansion_factor <= 0:
            raise ValueError(
                f"expansion_factor must be positive, got {expansion_factor}."
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in the range [0.0, 1.0), got {dropout}."
            )

        # Store configuration for forward() and for inspection/tests.
        self.embedding_dim = embedding_dim
        self.expansion_factor = expansion_factor
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # 1. Expand: each 128-dim vector -> a 512-dim vector.
        #    Weight shape: (512, 128). Output shape: (B, T, 512).
        self.input_projection = nn.Linear(embedding_dim, hidden_dim)

        # 2. GELU activation (applied element-wise, shape unchanged).
        #    GELU is a smooth non-linearity: small negative inputs pass
        #    a little signal, large positive inputs pass almost fully.
        #    The non-linearity is essential — without it, two stacked
        #    Linear layers would collapse into a single Linear layer.
        self.activation = nn.GELU()

        # 3. Project back: 512-dim -> 128-dim.
        #    Weight shape: (128, 512). Output shape: (B, T, 128).
        self.output_projection = nn.Linear(hidden_dim, embedding_dim)

        # 4. Dropout (training only) for regularization.
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform each token vector independently.

        Args:
            x: Float tensor of shape ``(batch_size, sequence_length,
                embedding_dim)``, e.g. ``(64, 128, 128)``.

        Returns:
            Tensor of the same shape as ``x``. The batch and sequence
            dimensions pass through untouched; only each token's
            128-dim vector is recomputed (via the 512-dim expansion).

        Raises:
            ValueError: If ``x`` is not 3-D or its last dimension is
                not ``embedding_dim``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape (batch_size, sequence_length, "
                f"embedding_dim), got shape {tuple(x.shape)} "
                f"({x.ndim}-D)."
            )
        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected last dimension {self.embedding_dim} "
                f"(embedding_dim), got {x.shape[-1]}."
            )

        # (B, T, 128) -> (B, T, 512)
        hidden = self.input_projection(x)
        # Non-linearity, element-wise: (B, T, 512) -> (B, T, 512)
        hidden = self.activation(hidden)
        # (B, T, 512) -> (B, T, 128), then dropout (training only).
        output = self.output_projection(hidden)
        output = self.dropout_layer(output)
        return output


class TransformerBlock(nn.Module):
    """One pre-LayerNorm Transformer block.

    Data flow (shapes: B=batch, T=sequence length, C=embedding_dim=128)::

        x ──────────────────────────────╮ (residual)
        ├─> LayerNorm1 ─> Attention ────┼─(+)─> y
        y ──────────────────────────────╮ (residual)
        ├─> LayerNorm2 ─> FeedForward ──┼─(+)─> output

    i.e. ``x = x + attention(layer_norm_1(x))`` followed by
    ``x = x + feed_forward(layer_norm_2(x))``. Input and output both
    have shape ``(B, T, C)``, so blocks can be stacked.

    Args:
        embedding_dim: Vector size flowing through the block (128).
        num_heads: Number of attention heads (4), passed to
            ``MultiHeadSelfAttention``.
        block_size: Maximum sequence length (128), also enforced by
            the attention sublayer.
        dropout: Dropout probability for attention and feed-forward
            sublayers (0.1).
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 4,
        block_size: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.block_size = block_size
        self.dropout = dropout

        # Sublayer 1: normalize, then attention.
        # LayerNorm(128) normalizes each token's 128-dim vector
        # (zero mean, unit variance across its features, then a
        # learnable per-feature scale/shift).
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            block_size=block_size,
            dropout=dropout,
        )

        # Sublayer 2: normalize, then feed-forward.
        self.layer_norm2 = nn.LayerNorm(embedding_dim)
        self.feed_forward = FeedForward(
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one Transformer block.

        Args:
            x: Float tensor of shape ``(batch_size, sequence_length,
                embedding_dim)``, e.g. ``(64, 128, 128)`` from the
                embedding layer. Must be on the same device as this
                module. Shorter sequences are supported.

        Returns:
            Tensor with the same shape as ``x``.

        Raises:
            ValueError: If ``x`` is not 3-D, its last dimension is not
                ``embedding_dim``, or the sequence length exceeds
                ``block_size`` (the maximum the attention sublayer
                supports).
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape (batch_size, sequence_length, "
                f"embedding_dim), got shape {tuple(x.shape)} "
                f"({x.ndim}-D)."
            )
        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected last dimension {self.embedding_dim} "
                f"(embedding_dim), got {x.shape[-1]}."
            )
        sequence_length = x.shape[1]
        if sequence_length > self.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block_size "
                f"{self.block_size}: the attention sublayer supports at "
                f"most {self.block_size} positions. Shorten the input "
                f"or increase block_size."
            )

        # --- Sublayer 1: attention with residual connection ---------------
        # Normalize a COPY of x for attention; the ORIGINAL x travels
        # along the residual path untouched and is added back afterwards.
        # Shapes: (B, T, C) -> LayerNorm -> (B, T, C)
        #         -> Attention -> (B, T, C) -> + x -> (B, T, C)
        x = x + self.attention(self.layer_norm1(x))

        # --- Sublayer 2: feed-forward with residual connection ------------
        # Same pattern: normalize, transform each token independently,
        # add the pre-sublayer result back.
        # Shapes: (B, T, C) -> LayerNorm -> (B, T, C)
        #         -> FeedForward (128->512->128) -> (B, T, C) -> + x
        x = x + self.feed_forward(self.layer_norm2(x))

        return x  # (B, T, C) — unchanged shape, ready to stack


if __name__ == "__main__":
    # Quick manual demo: uv run python src/transformer_block.py
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    feed_forward = FeedForward().to(device)
    block = TransformerBlock().to(device)
    block.eval()

    demo_x = torch.randn(64, 128, 128, device=device)
    with torch.no_grad():
        ff_output = feed_forward(demo_x)
        block_output = block(demo_x)

    print(f"Device: {device}")
    print(f"FeedForward: hidden_dim={feed_forward.hidden_dim}, "
          f"input {tuple(demo_x.shape)} -> output {tuple(ff_output.shape)}")
    print(f"TransformerBlock: input {tuple(demo_x.shape)} -> "
          f"output {tuple(block_output.shape)}")
    print(f"Output dtype: {block_output.dtype}")

    def count(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    print(f"Parameters: FeedForward={count(feed_forward):,}, "
          f"attention={count(block.attention):,}, "
          f"LayerNorms={count(block.layer_norm1) + count(block.layer_norm2):,}, "
          f"whole block={count(block):,}")
