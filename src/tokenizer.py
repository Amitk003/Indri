"""Character-level tokenizer for INDRI.

A character-level tokenizer treats every single character (letter,
punctuation mark, space, newline, ...) as one token.

Example:
    >>> tokenizer = CharacterTokenizer("abca")
    >>> tokenizer.encode("cab")
    [2, 0, 1]
    >>> tokenizer.decode([2, 0, 1])
    'cab'

The vocabulary is built from the text passed to the constructor, so the
tokenizer can only encode characters that appeared in that text.
"""


class CharacterTokenizer:
    """Maps characters to integer IDs and back.

    Args:
        text: The complete training text. Every unique character in it
            becomes part of the vocabulary.

    Attributes:
        vocab: Sorted list of every unique character in ``text``.
            Sorting makes the vocabulary deterministic: building a
            tokenizer twice from the same text always gives the same IDs.
        stoi: Dict mapping character -> integer ID ("string to int").
            Example: ``{'a': 0, 'b': 1}``
        itos: Dict mapping integer ID -> character ("int to string").
            Example: ``{0: 'a', 1: 'b'}``
        vocab_size: Number of unique characters, i.e. ``len(vocab)``.
    """

    def __init__(self, text: str) -> None:
        if not isinstance(text, str):
            raise TypeError(
                f"CharacterTokenizer expects a string of training text, "
                f"got {type(text).__name__} instead."
            )
        if len(text) == 0:
            raise ValueError(
                "Cannot build a vocabulary from empty text: "
                "pass the complete training text to the constructor."
            )

        # 1. Find all unique characters and sort them.
        #    set(text) removes duplicates; sorted() gives a stable,
        #    deterministic order (e.g. '\n' first, then ' ', '!', ...).
        self.vocab: list[str] = sorted(set(text))

        # 2. stoi: character -> integer ID, by position in the vocab.
        self.stoi: dict[str, int] = {
            character: index for index, character in enumerate(self.vocab)
        }

        # 3. itos: integer ID -> character (the exact inverse of stoi).
        self.itos: dict[int, str] = {
            index: character for character, index in self.stoi.items()
        }

        # 4. Store the vocabulary size for later use (e.g. model sizing).
        self.vocab_size: int = len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of integer token IDs.

        Args:
            text: The string to encode. Every character in it must have
                appeared in the training text given to the constructor.

        Returns:
            A list with one integer ID per character, in order.

        Raises:
            TypeError: If ``text`` is not a string.
            ValueError: If ``text`` contains a character that is not in
                the vocabulary.
        """
        if not isinstance(text, str):
            raise TypeError(
                f"encode() expects a string, got {type(text).__name__} instead."
            )

        token_ids: list[int] = []
        for position, character in enumerate(text):
            # Look the character up in stoi. If it was never seen during
            # vocabulary construction, fail loudly instead of silently
            # producing a wrong ID.
            if character not in self.stoi:
                raise ValueError(
                    f"Unknown character {character!r} at position {position}: "
                    f"it is not in the vocabulary. Build the tokenizer from "
                    f"text that contains this character (vocabulary size "
                    f"is {self.vocab_size})."
                )
            token_ids.append(self.stoi[character])
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """Convert a list of integer token IDs back into a string.

        Args:
            token_ids: IDs produced by :meth:`encode`, each in the
                range ``0`` to ``vocab_size - 1``.

        Returns:
            The decoded string, with one character per token ID.

        Raises:
            TypeError: If any token ID is not an integer.
            ValueError: If any token ID is outside the valid range.
        """
        characters: list[str] = []
        for position, token_id in enumerate(token_ids):
            # bool is a subclass of int in Python, so exclude it explicitly:
            # True/False are not meaningful token IDs.
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError(
                    f"Token ID at position {position} must be an int, "
                    f"got {type(token_id).__name__} ({token_id!r}) instead."
                )
            if token_id not in self.itos:
                raise ValueError(
                    f"Invalid token ID {token_id} at position {position}: "
                    f"valid IDs range from 0 to {self.vocab_size - 1} "
                    f"(vocabulary size is {self.vocab_size})."
                )
            characters.append(self.itos[token_id])

        # ''.join(...) glues the single characters back into one string.
        return "".join(characters)

    def __len__(self) -> int:
        """Return the vocabulary size, so ``len(tokenizer)`` works."""
        return self.vocab_size
