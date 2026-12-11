"""Installed record transformations over the literal Qwen input token spellings."""
import torch

from torch.nn.functional import pad

from .board_runtime import GridMachine
from .primitives import RecordSpelling


def _classify_records(chars):
    """Split a single expanded byte row into lowercase words and signed decimal records."""
    content = (chars != ord(" ")) & (chars != ord("\n")) & (chars != ord("\t"))
    starts = (content & ~pad(content[:-1], (1, 0))).nonzero().flatten()
    ends = (content & ~pad(content[1:], (0, 1))).nonzero().flatten()
    if not len(starts):
        raise ValueError("Expected at least one record")
    words, integers = [], []
    for start, end in zip(starts, ends):
        piece = chars[start:end + 1]
        if ((piece >= ord("a")) & (piece <= ord("z"))).all():
            words.append(piece)
            continue
        negative = int(piece[0]) == ord("-")
        digits = piece[1:] if negative else piece
        if not len(digits) or not ((digits >= ord("0")) & (digits <= ord("9"))).all():
            raise ValueError("Expected lowercase ASCII words and signed decimal integers")
        integers.append((negative, digits))
    return words, integers


class RecordMachine(GridMachine):
    def __init__(self, engine):
        super().__init__(engine)
        self.spelling = RecordSpelling(engine.tok)
        self.alphabet = torch.full((128,), -1)
        for ch in " abcdefghijklmnopqrstuvwxyz":
            ids = engine.encode(ch)
            if len(ids) != 1:
                raise ValueError("Expected a single token for each ASCII letter and space")
            self.alphabet[ord(ch)] = ids[0]

    @torch.inference_mode()
    def run(self, config, text):
        """Interpret the compiled value operations, then send write IDs to the model."""
        ids = self.engine.encode(text)
        if not ids:
            raise ValueError("Expected at least one record")
        expanded, _, _, _ = self.spelling.expand(torch.tensor([ids]))
        chars = expanded[0]
        words, integers = _classify_records(chars)
        for op in config["record_ops"]:
            if op == "WORDS":
                value = words
            elif op == "INTEGERS":
                value = integers
            elif op == "REVERSE":
                value = list(reversed(value))
            elif op == "LAST":
                if not value:
                    raise ValueError("LAST requires at least one word")
                value = value[-1]
            elif op == "FIRST CHARACTER":
                value = value[:1]
            elif op == "JOIN SPACE":
                pieces = []
                for word in value:
                    if pieces:
                        pieces.append(chars.new_tensor([ord(" ")]))
                    pieces.append(word)
                value = torch.cat(pieces) if pieces else chars[:0]
            elif op == "SUM":
                total = 0
                for negative, digits in value:
                    number = 0
                    for digit in digits.tolist():
                        number = number * 10 + digit - ord("0")
                    total += -number if negative else number
                value = total
            elif op == "WRITE CHARACTERS":
                writes = torch.cat((self.alphabet[value], self.symbols[11:12]))
            elif op == "WRITE DECIMAL":
                writes = self.decimal_ids(value)
        return self.emit(text, writes)
