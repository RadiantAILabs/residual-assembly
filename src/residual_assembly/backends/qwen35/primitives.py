"""Tensor instructions for complete-word matching and indexed occurrence lookup."""
from dataclasses import dataclass

import torch
from torch.nn.functional import pad


@dataclass
class Address:
    """Inclusive token bounds, validity and whole-anchor match count for each lane."""

    start: torch.Tensor
    end: torch.Tensor
    valid: torch.Tensor
    occurrences: torch.Tensor


class RecordSpelling:
    """Immutable byte-level BPE vocabulary metadata for the ASCII record language."""

    def __init__(self, tokenizer):
        vocab = tokenizer.get_vocab()
        pieces = [b"\xff"] * (max(vocab.values()) + 1)
        for piece, token in vocab.items():
            # 255 marks a non-ASCII byte or an unknown spelling.
            text = piece.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
            pieces[token] = bytes(ord(c) if ord(c) < 128 else 255 for c in text) or b"\xff"
        self.lengths = torch.tensor([len(piece) for piece in pieces])
        self.offsets = self.lengths.cumsum(0) - self.lengths
        self.storage = torch.frombuffer(bytearray(b"".join(pieces)), dtype=torch.uint8)

    def expand(self, ids):
        """Expand token IDs to padded byte rows, retaining each byte's source token index."""
        lengths = self.lengths[ids]
        ends = lengths.cumsum(1)
        total = ends[:, -1]
        positions = torch.arange(int(total.max())).expand(ids.size(0), -1).contiguous()
        token = torch.searchsorted(ends.contiguous(), positions, right=True).clamp_max(ids.size(1) - 1)
        offset_in_piece = positions - (ends - lengths).gather(1, token)
        index = self.offsets[ids].gather(1, token) + offset_in_piece.clamp_min(0)
        chars = self.storage[index.clamp_max(self.storage.numel() - 1)].long()
        chars = chars.masked_fill(positions >= total[:, None], 0)
        return chars, token, positions, total

    def predecessor(self, ids, anchor, ordinal, prefix=b""):
        """Locate the preceding word in source order for each one-based anchor occurrence."""
        chars, token, pos, total = self.expand(ids)
        if prefix:
            prefix_bytes = torch.tensor(list(prefix))
            if chars.size(1) < len(prefix) or not torch.all(chars[:, :len(prefix)] == prefix_bytes):
                raise ValueError("Input does not match the compiled prompt format")
            newline = (pos >= len(prefix)) & (chars == ord("\n"))
            end = torch.where(newline, pos, total[:, None]).amin(1)
        else:
            end = total

        payload = (pos >= len(prefix)) & (pos < end[:, None])
        letters = (chars >= ord("a")) & (chars <= ord("z")) & payload
        digits = (chars >= ord("0")) & (chars <= ord("9")) & payload
        spaces = (chars == ord(" ")) & payload
        previous_letter = pad(letters[:, :-1], (1, 0))
        previous_digit = pad(digits[:, :-1], (1, 0))
        joined_records = (letters & previous_digit) | (digits & previous_letter)
        valid_syntax = (~payload | letters | digits | spaces).all(1) & ~joined_records.any(1)
        starts = letters & ~previous_letter
        ends = letters & ~pad(letters[:, 1:], (0, 1))

        # Compare at every possible start, ignoring padding in a lane's anchor.
        width = anchor.size(1)
        target_length = (anchor != 0).sum(1)
        windows = pad(chars, (0, width)).unfold(1, width, 1)[:, :chars.size(1)]
        byte_matches = (windows == anchor[:, None, :]) | (anchor[:, None, :] == 0)
        last = (pos + target_length[:, None] - 1).clamp(0, chars.size(1) - 1)
        matches = starts & byte_matches.all(2) & ends.gather(1, last)
        nth = matches & (matches.long().cumsum(1) == ordinal[:, None])
        selected = torch.where(nth, pos, -1).amax(1)

        # A predecessor can be separated from the selected word by integer records.
        previous_end = torch.where(ends & (pos < selected[:, None]), pos, -1).amax(1)
        previous_start = torch.where(starts & (pos <= previous_end[:, None]), pos, -1).amax(1)
        valid = valid_syntax & (ordinal > 0) & (target_length > 0) & (selected >= 0) & (previous_start >= 0)

        def to_token(byte_indices):
            return token.gather(1, byte_indices.clamp_min(0)[:, None]).squeeze(1)

        return Address(to_token(previous_start), to_token(previous_end), valid, matches.sum(1))


def operands(anchors, ordinals):
    """Pack variable-width ASCII words and their one-based ordinals into batch tensors."""
    if any(not a or not a.isascii() or not a.isalpha() or not a.islower() for a in anchors):
        raise ValueError("Anchor must be an ASCII lowercase word")
    width = max(map(len, anchors))
    encoded = torch.tensor([list(a.encode()) + [0] * (width - len(a)) for a in anchors])
    return encoded, torch.as_tensor(ordinals)


def newline_token(engine):
    """Return the single source embedding ID used for a model-emitted LF boundary."""
    ids = engine.encode("\n")
    if len(ids) != 1:
        raise ValueError("RETURN LF requires one token for a newline")
    return ids[0]
