"""Token + positional embedding layer for INDRI.

This is the first learnable part of the model. It turns a batch of
integer token IDs into floating-point vectors that the Transformer
blocks (built later) can work with:

    token IDs      (batch_size, sequence_length)
        -> token embeddings     (batch_size, sequence_length, embedding_dim)
        -> + positional embeddings (same shape, broadcast)
        -> output               (batch_size, sequence_length, embedding_dim)

Two ``nn.Embedding`` lookup tables are used:

  * **Token embeddings** — one learnable 128-number vector for each of
    the 65 possible token IDs. The model learns these vectors during
    training, so characters that behave similarly can end up with
    similar vectors.
  * **Positional embeddings** — one learnable 128-number vector for
    each position 0..127 inside a sequence. Attention itself does not
    know the order of tokens, so this tells the model "this token is
    at position 3, that one at position 7", etc.

The two vectors are *added* element-wise (not concatenated), so the
output keeps the same ``embedding_dim`` size and every token vector
carries both "which character" and "where in the sequence" information.
"""

import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):
    """Convert token IDs into token + positional embedding vectors.

    Args:
        vocab_size: Number of possible token IDs (65 for INDRI).
        embedding_dim: Size of every embedding vector (128).
        block_size: Maximum sequence length / number of positions the
            model supports (128).

    Attributes:
        token_embedding: ``nn.Embedding`` lookup table with weight
            shape ``(vocab_size, embedding_dim)`` == ``(65, 128)``.
            Row ``k`` is the vector for token ID ``k``.
        position_embedding: ``nn.Embedding`` lookup table with weight
            shape ``(block_size, embedding_dim)`` == ``(128, 128)``.
            Row ``t`` is the vector for sequence position ``t``.
    """

    def __init__(
        self,
        vocab_size: int = 65,
        embedding_dim: int = 128,
        block_size: int = 128,
    ) -> None:
        super().__init__()

        # Store the configuration so forward() (and later code) can use it.
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.block_size = block_size

        # Token embedding table: a learnable (65, 128) matrix.
        # nn.Embedding(num_embeddings, embedding_dim) creates a weight
        # tensor of that shape, initialized with random values.
        # Looking up an ID simply selects ("gathers") the matching row.
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)

        # Positional embedding table: a learnable (128, 128) matrix —
        # one vector for each position 0..127 in a sequence.
        self.position_embedding = nn.Embedding(block_size, embedding_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed a batch of token IDs.

        Args:
            token_ids: Integer tensor of shape
                ``(batch_size, sequence_length)``, e.g. ``(64, 128)``
                straight from ``dataset.get_batch``. Must live on the
                same device as this module (call ``.to(device)`` on the
                module if you move inputs to CUDA).

        Returns:
            Floating-point tensor of shape
            ``(batch_size, sequence_length, embedding_dim)`` — for the
            default configuration and a full-length batch that is
            ``(64, 128, 128)``. For each token, the returned vector is
            its token embedding plus its positional embedding.

        Raises:
            ValueError: If ``token_ids`` is not 2-D, or if its sequence
                length exceeds ``block_size`` (positions beyond
                ``block_size - 1`` have no positional embedding).
        """
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected token_ids with shape "
                f"(batch_size, sequence_length), got shape "
                f"{tuple(token_ids.shape)} ({token_ids.ndim}-D)."
            )

        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block_size "
                f"{self.block_size}: positional embeddings only exist "
                f"for positions 0..{self.block_size - 1}. Shorten the "
                f"input or increase block_size."
            )

        # Position IDs for this sequence: [0, 1, 2, ..., sequence_length-1]
        # Shape: (sequence_length,)
        # CRITICAL: they must be created on the SAME device as the input
        # tensor, otherwise PyTorch cannot look them up in the positional
        # embedding table when the module/inputs are on CUDA.
        positions = torch.arange(sequence_length, device=token_ids.device)

        # Token embeddings: replace every token ID by its 128-number vector.
        #   Input:  (batch_size, sequence_length)          e.g. (64, 128)
        #   Output: (batch_size, sequence_length, embedding_dim)
        #                                                  e.g. (64, 128, 128)
        token_emb = self.token_embedding(token_ids)

        # Positional embeddings: one 128-number vector per position.
        #   positions: (sequence_length,)      e.g. (128,)
        #   Output:    (sequence_length, embedding_dim)  e.g. (128, 128)
        position_emb = self.position_embedding(positions)

        # Add element-wise. position_emb has one fewer dimension than
        # token_emb (no batch axis), so PyTorch BROADCASTS it: the same
        # position vectors are added to every row of the batch.
        #   (64, 128, 128) + (128, 128) -> (64, 128, 128)
        return token_emb + position_emb


if __name__ == "__main__":
    # Quick manual demo: uv run python src/embedding.py
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = TokenAndPositionEmbedding().to(device)

    demo_ids = torch.randint(
        low=0, high=65, size=(64, 128), dtype=torch.long, device=device
    )
    demo_output = model(demo_ids)

    print(f"Device: {device}")
    print(f"Token embedding table shape:    "
          f"{tuple(model.token_embedding.weight.shape)}")
    print(f"Position embedding table shape: "
          f"{tuple(model.position_embedding.weight.shape)}")
    print(f"Input token IDs shape:  {tuple(demo_ids.shape)}")
    print(f"Output embeddings shape: {tuple(demo_output.shape)}")
    print(f"Output dtype: {demo_output.dtype}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Learnable parameters: {n_params:,} "
          f"(65*128 token + 128*128 position)")
