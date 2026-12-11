"""Nominate at most one inverse of a locally proven stable permutation."""
import ast
from collections import Counter


def name(node):
    return node.id if isinstance(node, ast.Name) else None


def call(node, fn, n):
    return isinstance(node, ast.Call) and name(node.func) == fn and len(node.args) == n and not node.keywords


def assign(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return name(stmt.targets[0]), stmt.value
    return None, None


def index(node, variable, key):
    return isinstance(node, ast.Subscript) and name(node.value) == variable and (
        name(node.slice) == key if isinstance(key, str) else
        isinstance(node.slice, ast.Constant) and type(node.slice.value) is int and node.slice.value == key)


def sort_key(keywords):
    if len(keywords) == 1 and keywords[0].arg == 'key':
        return keywords[0].value


def lambda_arg(node):
    if isinstance(node, ast.Lambda) and len(node.args.args) == 1 and len(list(ast.iter_child_nodes(node.args))) == 1:
        return node.args.args[0].arg


def sequence(bound, fn, before, stores):
    if call(bound, 'len', 1):
        return name(bound.args[0])
    for stmt in fn.body[:before]:
        dest, val = assign(stmt)
        if dest and dest == name(bound) and stores[dest] == 1 and call(val, 'len', 1):
            return name(val.args[0])


def projections(fn, j, stores):
    """Yield (permutation, input, producer statements, related payload lines)."""
    dst, val = assign(fn.body[j])
    if not dst or stores[dst] != 1:
        return
    if isinstance(val, ast.Call) and name(val.func) == 'sorted' and len(val.args) == 1 and call(val.args[0], 'range', 1):
        seq = sequence(val.args[0].args[0], fn, j, stores)
        key = sort_key(val.keywords)
        if seq and ((isinstance(key, ast.Attribute) and name(key.value) == seq and key.attr == '__getitem__') or
                    (lambda_arg(key) and index(key.body, seq, lambda_arg(key)))):
            yield dst, seq, [fn.body[j]], []
    if not isinstance(val, ast.ListComp) or len(val.generators) != 1:
        return
    gen = val.generators[0]
    bag, vertex = name(gen.iter), name(gen.target)
    if not bag or not vertex or stores[bag] != 1 or gen.ifs or gen.is_async:
        return
    for a in range(j-2):
        base, empty = assign(fn.body[a])
        loop, sort = fn.body[a+1:a+3]
        if not (base == bag and isinstance(empty, ast.List) and not empty.elts and isinstance(loop, ast.For)
                and call(loop.iter, 'enumerate', 1) and isinstance(loop.target, ast.Tuple) and len(loop.target.elts) == 2
                and len(loop.body) == 1 and not loop.orelse and isinstance(loop.body[0], ast.Expr)
                and isinstance(sort, ast.Expr)):
            continue
        ix, value = map(name, loop.target.elts)
        append, ordered = loop.body[0].value, sort.value
        if not (ix and value and ix != value and isinstance(append, ast.Call) and isinstance(append.func, ast.Attribute)
                and name(append.func.value) == bag and append.func.attr == 'append' and not append.keywords
                and len(append.args) == 1 and isinstance(append.args[0], ast.Tuple)
                and isinstance(ordered, ast.Call) and isinstance(ordered.func, ast.Attribute)
                and name(ordered.func.value) == bag and ordered.func.attr == 'sort' and not ordered.args):
            continue
        pair = list(map(name, append.args[0].elts))
        key = sort_key(ordered.keywords)
        if len(pair) != 2 or set(pair) != {ix, value} or not lambda_arg(key):
            continue
        if not index(key.body, lambda_arg(key), pair.index(value)) or not index(val.elt, vertex, pair.index(ix)):
            continue
        # Reject aliases, mutation, filtering and extra uses of the pair list.
        allowed = {id(append.func.value), id(ordered.func.value), id(gen.iter)}
        related = []
        for st in fn.body[a+3:]:
            _, comp = assign(st)
            if isinstance(comp, ast.ListComp) and len(comp.generators) == 1:
                g = comp.generators[0]
                if (name(g.iter) == bag and not g.ifs and not g.is_async and name(g.target)
                        and index(comp.elt, name(g.target), pair.index(value))):
                    allowed.add(id(g.iter))
                    related.append(st)
        if all(id(n) in allowed for n in ast.walk(fn) if name(n) == bag and isinstance(n.ctx, ast.Load)):
            yield dst, name(loop.iter.args[0]), [fn.body[a], loop, sort, fn.body[j]], related


def propose(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    reserved = {'sorted', 'range', 'enumerate', 'len'}
    if any((isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in reserved)
           or (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in reserved)
           or (isinstance(n, ast.arg) and n.arg in reserved)
           or (isinstance(n, ast.alias) and (n.asname or n.name) in reserved) for n in ast.walk(tree)):
        return None
    ids = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    fresh = ['_inverse_rank', '_rank', '_original']
    if ids.intersection(fresh):
        return None
    lines = code.splitlines(keepends=True)
    candidates = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        stores = Counter(n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        args = {a.arg for a in fn.args.args}
        for j, st in enumerate(fn.body):
            for perm, seq, producers, related in projections(fn, j, stores):
                if seq not in args or stores[seq] or perm in args:
                    continue
                uses = [n for n in ast.walk(fn) if name(n) == perm and isinstance(n.ctx, ast.Load)]
                if len(uses) != 1:
                    continue
                for k, loop in enumerate(fn.body[j+1:], j+1):
                    if not (isinstance(loop, ast.For) and name(loop.target) and call(loop.iter, 'range', 1)
                            and sequence(loop.iter.args[0], fn, k, stores) == seq):
                        continue
                    var = name(loop.target)
                    sinks = {name(n.value) for n in ast.walk(loop) if isinstance(n, ast.Subscript)
                             and isinstance(n.ctx, ast.Store) and name(n.slice) == var}
                    rets = {name(n.value) for n in fn.body[k+1:] if isinstance(n, ast.Return)}
                    if len((sinks & rets) - {None}) != 1:
                        continue
                    for read in loop.body:
                        target, v = assign(read)
                        if not target or not index(v, perm, var) or v.value is not uses[0]:
                            continue
                        # Only complete physical lines with a single statement. All retained bytes are ASCII at edit columns.
                        if (st.lineno != st.end_lineno or read.lineno != read.end_lineno or
                                not lines[st.end_lineno-1].endswith('\n') or
                                lines[st.lineno-1][:st.col_offset].strip() or lines[read.lineno-1][:read.col_offset].strip()):
                            continue
                        line = lines[read.lineno-1].encode()
                        if line[v.value.col_offset:v.value.end_col_offset] != perm.encode():
                            continue
                        indent = lines[st.lineno-1][:st.col_offset]
                        patch = list(lines)
                        patch[read.lineno-1] = (line[:v.value.col_offset] + fresh[0].encode() + line[v.value.end_col_offset:]).decode()
                        patch.insert(st.end_lineno, f'{indent}_inverse_rank = [0] * len({perm})\n'
                                     f'{indent}for _rank, _original in enumerate({perm}):\n'
                                     f'{indent}    _inverse_rank[_original] = _rank\n')
                        changed = ''.join(patch)
                        ast.parse(changed)
                        def excerpts(nodes):
                            return '\n'.join(lines[n-1].strip() for n in sorted(set(nodes)))
                        p = [i for n in producers + related for i in range(n.lineno, n.end_lineno+1)]
                        c = [loop.lineno, read.lineno]
                        for n in ast.walk(loop):
                            if isinstance(n, ast.Name) and n.id == target or isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store):
                                c.append(n.lineno)
                        candidates.append(dict(code=changed, perm=perm, seq=seq, query=var, value=target,
                                               producer=excerpts(p), consumer=excerpts(c), producer_lines=sorted(set(p)),
                                               consumer_lines=sorted(set(c)), projection_line=st.lineno, lookup_line=read.lineno))
    if len(candidates) == 1:
        return candidates[0]
