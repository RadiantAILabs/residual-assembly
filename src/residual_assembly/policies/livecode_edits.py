"""Form the finite menu and splice byte-addressed AST Name slices. No execution."""
import ast
from itertools import product

from .livecode_source import need


def options(code, line, statement):
    lines = code.splitlines(keepends=True)
    if not 1 <= line <= len(lines) or lines[line-1].strip() != statement:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    hits = [s for s in ast.walk(tree) if isinstance(s, ast.stmt) and s.lineno == line]
    if len(hits) != 1 or not isinstance(hits[0], ast.If):
        return []
    test = hits[0].test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or test.end_lineno != line:
        return []
    spans = []
    for operand in (test.left, *test.comparators):
        if isinstance(operand, ast.Subscript):
            if not isinstance(operand.value, ast.Name) or not isinstance(operand.slice, ast.Name):
                return []
            s = operand.slice
            spans.append((s.col_offset, s.end_col_offset))
        elif not isinstance(operand, (ast.Name, ast.Constant)):
            return []
    if not spans:
        return []
    raw = lines[line-1].encode()
    menu = []
    for offsets in product((0, -1, 1), repeat=len(spans)):
        changed = raw
        for (a,b), offset in reversed(list(zip(spans, offsets, strict=True))):
            if offset:
                suffix = b' - 1' if offset == -1 else b' + 1'
                changed = changed[:b] + suffix + changed[b:]
        new_line = changed.decode()
        proposal = ''.join([*lines[:line-1], new_line, *lines[line:]])
        ast.parse(proposal)
        menu.append(dict(label=str(len(menu)), offsets=list(offsets), statement=new_line.strip(), code=proposal))
    return menu


def splice(answer, original, repaired, extract):
    stripped = answer.strip()
    lines = stripped.split('\n')
    fences = [i for i,l in enumerate(lines) if '```' in l]
    a,b = fences[-2:]
    need('\n'.join(lines[a+1:b]) == original, 'original fence')
    start = len(answer)-len(answer.lstrip()) + sum(len(l)+1 for l in lines[:a+1])
    need(answer[start:start+len(original)] == original, 'raw address')
    value = answer[:start] + repaired + answer[start+len(original):]
    need(extract(value) == repaired, 'pinned extraction')
    return value


def accepts(base, changed, v, count):
    return (changed and base['exception'] == 'IndexError' and base['status'] == 'program_failure'
            and base['reached'] > 0 and base['parser']['status'] == 'valid'
            and v['status'] == 'pass' and v['parser']['status'] == 'valid'
            and v['tests'] == v['passed'] == v['reached'] == count > 0 and v['skipped'] == 0)
