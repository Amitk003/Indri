"""Causal multi-head self-attention for INDRI (from scratch).

Self-attention lets every token in a sequence "look at" the other
tokens and gather information from the ones most relevant to it, so
each position's output vector becomes a context-aware mixture of the
sequence's values.

This module implements the standard **scaled dot-product causal
self-attention** manually with plain PyTorch tensor operations
(no ``nn.MultiheadAttention`` etc.), following these steps:

  1. Project the input into Query (Q), Key (K) and Value (V) vectors.
  2. Split the 128-dim embedding into 4 heads of 32 dims each, and run
     attention independently in each head ("multi-head").
  3. Scores = Q @ K^T, scaled by 1/sqrt(head_dim).
  4. Mask out future positions (causal mask) with -inf before softmax,
     so a position can never see tokens that come after it.
  5. Softmax scores -> attention weights; apply them to V.
  6. Concatenate the heads back to 128 dims and apply a final linear
     output projection.

Shape summary for the normal input ``x`` of shape (64, 128, 128):

    Q, K, V after projections:   (64, 128, 128)
    after splitting into heads:  (64, 4, 128, 32)   # (B, H, T, head_dim)
    attention scores/weights:    (64, 4, 128, 128)  # (B, H, T, T)
    per-head output:             (64, 4, 128, 32)
    heads combined:              (64, 128, 128)    # back to (B, T, C)
    final output:                (64, 128, 128)
"""

import math

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention.

    Args:
        embedding_dim: Size of each input vector (128). The Q/K/V
            projections also produce vectors of this size, which are
            then split across heads.
        num_heads: Number of independent attention heads (4).
        head_dim: Dimensions per head. Derived as
            ``embedding_dim // num_heads`` (128 // 4 = 32) when not
            given; if given, it must match that value.
        block_size: Maximum sequence length supported (128). Longer
            inputs raise ``ValueError`` in :meth:`forward`.
        dropout: Dropout probability applied to the attention weights
            and to the output, during training only (0.1).

    Attributes:
        query_projection, key_projection, value_projection:
            Learnable ``nn.Linear`` layers mapping ``embedding_dim``
            to ``embedding_dim``.
        output_projection: Final learnable ``nn.Linear`` mixing the
            concatenated heads back together.
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_heads: int = 4,
        head_dim: int | None = None,
        block_size: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # --- Validate configuration -------------------------------------
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}.")
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads}) so it can be split evenly "
                f"across heads."
            )

        derived_head_dim = embedding_dim // num_heads  # 128 // 4 = 32
        if head_dim is None:
            head_dim = derived_head_dim
        elif head_dim != derived_head_dim:
            raise ValueError(
                f"head_dim ({head_dim}) must equal embedding_dim // "
                f"num_heads ({embedding_dim} // {num_heads} = "
                f"{derived_head_dim}) for the heads to combine back "
                f"to embedding_dim."
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                f"dropout must be in the range [0.0, 1.0), got {dropout}."
            )

        # Store the configuration for forward().
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dropout = dropout

        # Scaling factor for the dot-product scores (see forward()).
        self.scale = 1.0 / math.sqrt(head_dim)

        # --- Learnable Q/K/V projections ---------------------------------
        # Each is a Linear layer (embedding_dim -> embedding_dim) with
        # its own weight matrix and bias, so Q, K and V projections are
        # learned independently:
        #   x @ W_q^T + b_q = Q,  x @ W_k^T + b_k = K,  x @ W_v^T + b_v = V
        self.query_projection = nn.Linear(embedding_dim, embedding_dim)
        self.key_projection = nn.Linear(embedding_dim, embedding_dim)
        self.value_projection = nn.Linear(embedding_dim, embedding_dim)

        # Final projection that mixes the concatenated head outputs.
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

        # Dropout (inactive in eval mode): one on the attention weights
        # mid-computation, one on the final output.
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply causal multi-head self-attention.

        Args:
            x: Floating-point input of shape
                ``(batch_size, sequence_length, embedding_dim)``, e.g.
                ``(64, 128, 128)`` straight from the embedding layer.
                Must be on the same device as this module.

        Returns:
            Tensor of the same shape as ``x``:
            ``(batch_size, sequence_length, embedding_dim)``. Each
            output vector is a context-aware mixture of the value
            vectors of positions up to and including its own position
            (never future positions — this is what "causal" means).

        Raises:
            ValueError: If ``x`` is not 3-D, its last dimension is not
                ``embedding_dim``, or the sequence length exceeds
                ``block_size``.
        """
        if x.ndim != 3:
            raise ValueError(
                f"Expected x with shape (batch_size, sequence_length, "
                f"embedding_dim), got shape {tuple(x.shape)} "
                f"({x.ndim}-D)."
            )
        batch_size, sequence_length, embedding_dim = x.shape

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                f"Expected last dimension {self.embedding_dim} "
                f"(embedding_dim), got {embedding_dim}."
            )
        if sequence_length > self.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block_size "
                f"{self.block_size}: this attention module supports at "
                f"most {self.block_size} positions. Shorten the input "
                f"or increase block_size."
            )

        # --- 1. Q, K, V projections --------------------------------------
        # Shape: (B, T, C) -> (B, T, C) for each of Q, K, V.
        # (B=batch_size=64, T=sequence_length=128, C=embedding_dim=128)
        query = self.query_projection(x)
        key = self.key_projection(x)
        value = self.value_projection(x)

        # --- 2. Split into heads ------------------------------------------
        # view(B, T, H, head_dim): carve the last dim C=128 into
        # H=4 chunks of head_dim=32 (head 0 gets dims 0-31, head 1
        # gets 32-63, ...). transpose(1, 2) then moves the head axis
        # before the sequence axis so each head becomes an independent
        # "row" that matmul can process in parallel:
        #   (B, T, H*head_dim) -> (B, T, H, head_dim) -> (B, H, T, head_dim)
        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        query = split_heads(query)    # (B, H, T, head_dim) = (64, 4, 128, 32)
        key = split_heads(key)        # (B, H, T, head_dim)
        value = split_heads(value)    # (B, H, T, head_dim)

        # --- 3. Scaled dot-product scores ---------------------------------
        # key.transpose(-2, -1): (B, H, head_dim, T)
        # query @ K^T:           (B, H, T, T)
        # Entry [.., i, j] = dot product of the query at position i
        # with the key at position j: "how much should position i
        # attend to position j?"
        scores = query @ key.transpose(-2, -1)  # (B, H, T, T)

        # Scale by 1/sqrt(head_dim). Dot products of random vectors
        # grow in magnitude with the dimension (std ~ sqrt(head_dim));
        # without scaling they become huge, the softmax saturates to a
        # one-hot vector, and gradients nearly vanish.
        scores = scores * self.scale

        # --- 4. Causal mask ------------------------------------------------
        # Build a (T, T) boolean mask ON THE INPUT'S DEVICE (works on
        # CPU and CUDA) sized for the ACTUAL sequence length, so
        # shorter sequences work too:
        #   ones().triu(diagonal=1) marks every (row i, column j) with
        #   j > i — i.e. key positions in the FUTURE of query position i.
        #          j=0  1  2  3
        #   i=0  [ .   X  X  X ]
        #   i=1  [ .   .  X  X ]
        #   i=2  [ .   .  .  X ]
        #   i=3  [ .   .  .  . ]
        # masked_fill sets those scores to -inf. The (T, T) mask
        # broadcasts over the leading (B, H) dimensions.
        causal_mask = torch.ones(
            sequence_length, sequence_length,
            dtype=torch.bool, device=x.device,
        ).triu(diagonal=1)

        # -inf becomes probability exactly 0 after softmax (exp(-inf)=0),
        # so future positions contribute nothing — without NaNs, because
        # every row still has at least its own position unmasked.
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # --- 5. Attention weights and weighted values ----------------------
        # softmax over the LAST dim (key positions j) so each query
        # position i gets weights summing to 1.
        #   scores: (B, H, T, T) -> attention_weights: (B, H, T, T)
        attention_weights = torch.softmax(scores, dim=-1)

        # Dropout on the weights (training only): randomly zeroes some
        # weights (rescaling the rest) to discourage over-reliance on
        # any single position.
        attention_weights = self.attention_dropout(attention_weights)

        # Weighted sum of values:
        #   (B, H, T, T) @ (B, H, T, head_dim) -> (B, H, T, head_dim)
        # Each output vector is a blend of value vectors, mostly from
        # positions the query attended strongly to.
        head_output = attention_weights @ value  # (B, H, T, head_dim)

        # --- 6. Combine heads and final projection -------------------------
        # transpose back to (B, T, H, head_dim), then merge the head
        # axis into the last dim:
        #   (B, H, T, head_dim) -> (B, T, H, head_dim) -> (B, T, C)
        # .contiguous() is required before view() because transpose
        # makes the memory layout non-contiguous.
        combined = head_output.transpose(1, 2).contiguous()
        combined = combined.view(
            batch_size, sequence_length, self.embedding_dim
        )  # (B, T, C) = (64, 128, 128)

        # Final learnable projection mixes the four heads' information,
        # then output dropout (training only).
        output = self.output_projection(combined)
        output = self.output_dropout(output)
        return output  # (B, T, C)


if __name__ == "__main__":
    # Quick manual demo: uv run python src/attention.py
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    attention = MultiHeadSelfAttention().to(device)
    attention.eval()

    demo_x = torch.randn(64, 128, 128, device=device)
    with torch.no_grad():
        demo_output = attention(demo_x)

    print(f"Device: {device}")
    print(f"Heads: {attention.num_heads}, head_dim: {attention.head_dim}, "
          f"scale: {attention.scale:.4f}")
    print(f"Input shape:  {tuple(demo_x.shape)}")
    print(f"Output shape: {tuple(demo_output.shape)}")
    print(f"Output dtype: {demo_output.dtype}")
    n_params = sum(p.numel() for p in attention.parameters())
    print(f"Learnable parameters: {n_params:,} "
          f"(4 Linear layers, each 128x128 weights + 128 biases)")
