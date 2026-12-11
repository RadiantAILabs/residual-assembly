"""Create ordered Merkle inclusion proofs over *predecision* documents only."""
from residual_assembly.policies.livecode_trust import leaf, node
from residual_assembly.policies.livecode_source import need


def batch(records):
    need(0 < len(records) <= 65536, "batch size")
    levels = [list(map(leaf, records))]
    while len(levels[-1]) > 1:
        level = levels[-1]
        levels.append([node(left,level[min(i+1,len(level)-1)]) for i,left in enumerate(level) if i%2 == 0])
    proofs = []
    for i in range(len(records)):
        path = []
        for level in levels[:-1]:
            other = min(i ^ 1, len(level)-1)
            path.append(["left" if i%2 else "right", level[other]])
            i //= 2
        proofs.append(path)
    return levels[-1][0], proofs
