from .fwe import require, table


def ids(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def board_layout(case, tok):
    text, anchor, spans = table(case)
    encoding = tok.encode(text, add_special_tokens=False)
    require(len(encoding.ids) <= 48, "copy input cap")
    # Offsets from decoded raw pieces include any leading space. Byte records are ASCII.
    pieces = [tok.decode([i], skip_special_tokens=False) for i in encoding.ids]
    require("".join(pieces) == text, "staged BPE round trip")
    boundaries = [0]
    for piece in pieces:
        boundaries.append(boundaries[-1] + len(piece))
    token_spans = []
    for a, b in spans:
        require(a in boundaries and b in boundaries, "word is not a whole source-piece span")
        token_spans.append([boundaries.index(a), boundaries.index(b)])
    newline, = ids(tok, "\n")
    return dict(table=text, input_ids=encoding.ids, anchor=anchor,
                         table_bytes=spans, token_spans=token_spans, newline_id=newline)


CHAT_START = "<|im_start|>user\n"


def source_register(case, source, layout, card, tok):
    """Bind the original source interval to its ordinal on the full, unfiltered table."""
    ordinal = case["cards"].index(card) + 2
    a, b = card["source_bytes"]
    lo, hi = case["corpus_bytes"]
    require(lo <= a < b <= hi and (a == lo or source[a-1:a].isspace())
            and (b == hi or source[b:b+1].isspace()), "original whole word")
    left, right = layout["table_bytes"][ordinal-1]
    start, end = layout["token_spans"][ordinal-1]
    table = layout["table"].encode()
    require(b" " + source[a:b] == table[left:right] == b" " + card["word"].encode(),
            "table record detached from original source")
    pieces, cursor = [], left
    for idx in range(start, end):
        token = layout["input_ids"][idx]
        piece = tok.decode([token], skip_special_tokens=False)
        nxt = cursor + len(piece.encode())
        require(table[cursor:nxt] == piece.encode(), "piece bytes")
        # The first space is board syntax, even when merged with source letters by BPE.
        s = a + max(0, cursor-left-1)
        t = a + nxt-left-1
        pieces.append(dict(table_token=idx, source_token_id=token, piece=piece,
                           table_bytes=[cursor,nxt], original_bytes=[s,t],
                           prompt_bytes=[len(CHAT_START)+s,len(CHAT_START)+t]))
        cursor = nxt
    require(cursor == right and pieces[-1]["original_bytes"][1] == b, "whole BPE coverage")
    return dict(ordinal=ordinal, anchor=layout["anchor"], original_bytes=[a,b],
                prompt_bytes=[len(CHAT_START)+a,len(CHAT_START)+b], table_bytes=[left,right],
                table_tokens=[start,end], pieces=pieces, terminal_id=layout["newline_id"])
