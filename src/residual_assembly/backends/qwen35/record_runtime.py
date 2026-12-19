"""Installed record transformations over the literal Qwen input token spellings."""
import torch

from torch.nn.functional import pad

from ...compiler.record_plan import TRANSITIONS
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
    target = "qwen.records"

    def __init__(self, engine):
        super().__init__(engine)
        self.spelling = RecordSpelling(engine.tok)
        self.alphabet = torch.full((128,), -1)
        for ch in " abcdefghijklmnopqrstuvwxyz":
            ids = engine.encode(ch)
            if len(ids) != 1:
                raise ValueError("Expected a single token for each ASCII letter and space")
            self.alphabet[ord(ch)] = ids[0]

    def _accepts(self, kind, value):
        def bytes_in(row, low, high, *, spaces=False):
            if (not isinstance(row, torch.Tensor) or row.layout != torch.strided
                    or row.dtype != torch.long or row.device.type != "cpu" or row.ndim != 1):
                return False
            valid = (row >= ord(low)) & (row <= ord(high))
            if spaces:
                valid |= row == ord(" ")
            return (spaces or row.numel() > 0) and bool(valid.all())

        if kind == "records":
            return (isinstance(value, tuple) and len(value) == 2
                    and self._accepts("words", value[0]) and self._accepts("integers", value[1])
                    and bool(value[0] or value[1]))
        if kind == "words":
            return isinstance(value, list) and all(bytes_in(w, "a", "z") for w in value)
        if kind == "integers":
            return isinstance(value, list) and all(
                isinstance(pair, tuple) and len(pair) == 2 and type(pair[0]) is bool
                and bytes_in(pair[1], "0", "9") for pair in value)
        if kind == "word":
            return bytes_in(value, "a", "z")
        if kind == "initial":
            return bytes_in(value, "a", "z") and len(value) == 1
        if kind == "characters":
            return bytes_in(value, "a", "z", spaces=True)
        if kind == "integer":
            return type(value) is int
        return self._write_ids(value)

    def _apply(self, op, value, chars):
        if op == "WORDS":
            return value[0]
        if op == "INTEGERS":
            return value[1]
        if op == "REVERSE":
            return list(reversed(value))
        if op == "LAST":
            if not value:
                raise ValueError("LAST requires at least one word")
            return value[-1]
        if op == "FIRST CHARACTER":
            return value[:1]
        if op == "JOIN SPACE":
            pieces = []
            for word in value:
                if pieces:
                    pieces.append(chars.new_tensor([ord(" ")]))
                pieces.append(word)
            return torch.cat(pieces) if pieces else chars[:0]
        if op == "SUM":
            total = 0
            for negative, digits in value:
                number = 0
                for digit in digits.tolist():
                    number = number * 10 + digit - ord("0")
                total += -number if negative else number
            return total
        if op == "WRITE CHARACTERS":
            return torch.cat((self.alphabet[value], self.symbols[11:12]))
        if op == "WRITE DECIMAL":
            return self.decimal_ids(value)
        raise ValueError(op)

    def _input(self, text):
        ids = self.engine.encode(text)
        if not ids:
            raise ValueError("Expected at least one record")
        expanded, _, _, _ = self.spelling.expand(torch.tensor([ids]))
        chars = expanded[0]
        return ids, chars, _classify_records(chars)

    @torch.inference_mode()
    def run(self, config, text):
        """Interpret the compiled value operations, then send write IDs to the model."""
        stages = self._stages(text)
        state = None
        if stages:
            with stages.open(-1, "INPUT ASCII_RECORDS", {}) as port:
                stages.send(port, "before", text)
                ids, chars, records = self._input(text)
                state = {"input_ids": ids, "chars": chars}
                value = stages.send(port, "after", records, lambda v: self._accepts("records", v), state)
                state["records"] = value
        else:
            _, chars, value = self._input(text)
        for pc, op in enumerate(config["record_ops"]):
            if stages:
                source, dest = TRANSITIONS[op]
                if op == "FIRST CHARACTER":
                    dest = "initial"
                value = stages.call(pc, op, state, value, lambda v: self._apply(op, v, chars),
                                    before=lambda v: self._accepts(source, v),
                                    after=lambda v: self._accepts(dest, v))
            else:
                value = self._apply(op, value, chars)
        return self._finish(text, value, stages, state)
