# Data-only programming challenges

The caller selects a program and supplies the operands. The problem statement and the expected result stay outside the model input. The two counter programs call frozen Qwen on short digit expressions internally. The two grid programs use installed stack operators and write the result through Qwen’s final residual. The two external-memory programs route single-token payloads through a tensor bank.

## Count complete pairs

Given N items, return how many disjoint pairs can be made. Supply N in register A and zero in B. `take 2 from items else done` consumes one pair before incrementing B. If either removal finds zero, it halts. B is the answer, including when a single item was left over. With input `3 0`, the final register values are `0 1`. [Solution](complete-pairs.ra)

## Cancel opposite-color stones

Given A red stones and B blue stones, remove one of each until a color runs out. Return **both** remaining counts. The program first removes a red stone. If blue is already empty, it restores that red stone before halting. That restoration matters for inputs such as `2 1`, whose final registers are `1 0`. [Solution](cancel-stones.ra)

Run either program from the repository root in the Qwen environment. Register strings in the final trace row are zero-padded decimal values. The `halted` field records whether the program completed.

```sh
export OMP_NUM_THREADS=4
ra-compile examples/challenges/complete-pairs.ra -o complete-pairs.tqc
ra-run complete-pairs.tqc --model "$QWEN_MODEL" --counters 3 0
ra-compile examples/challenges/cancel-stones.ra -o cancel-stones.tqc
ra-run cancel-stones.tqc --model "$QWEN_MODEL" --counters 2 1
```

Both programs use only `inc`, `decjz` and `halt`. Frozen Qwen computes each arithmetic result and branch bit. The runtime stores and streams the counter digits. Small examples keep live inference practical because these loops consume items one at a time.

## Cross the same terrain under two scoring rules

Move right or down from the top-left cell to the bottom-right cell. Include both endpoints. The input is a rectangular grid of signed integers; the shipped backend accepts 1–200 rows and columns and cell values from −1000 through 1000.

```text
0   6   0  0
3 100 100  0
3   3   3  0
```

| Problem | Best path on this input | Returned value |
|---|---|---:|
| **Minimum path sum.** Minimize the sum of all visited cells. | Cross the top row and go down the right edge. | 6 |
| **Minimum path peak.** Minimize the largest value visited. | Go down the left edge and cross the bottom row. | 3 |

The sum solution computes `min(right, down) − (0 − cell)`, using the available subtraction instruction for addition. The peak solution computes `max(min(right, down), cell)`. Its exit value is −1000, so it also handles paths containing only negative elevations. Both programs scan from bottom right and return the top-left result. The grid target executes the recurrence with installed integer operators; Qwen greedily emits the decimal result. [Sum solution](min-path-sum.ra) · [Peak solution](min-path-peak.ra) · [Input](terrain.txt)

```sh
for program in min-path-sum min-path-peak; do
  ra-compile "examples/challenges/$program.ra" -o "$program.tqc"
  ra-run "$program.tqc" --model "$QWEN_MODEL" --prompt-file examples/challenges/terrain.txt
done
```

## Rotate a ring of latent values

Given an ordered ring of distinct, occupied slots, rotate their payloads one place to the right. For `4 8 1`, slots D, I, J should read back `1 4 8`. Start by reading the last slot into a carry vector. At each slot, read its old vector before writing the carry, then carry that old vector to the next slot. The runtime passes the vectors directly between memory operations and decodes the final reads for display. [Readable source](rotate-ring.ra) · [TARDIS source](rotate-ring.tq) · [Input](rotate-ring.json)

```sh
ra-compile examples/challenges/rotate-ring.ra -o rotate.tqc
ra-run rotate.tqc --model "$QWEN_MODEL" --prompt-file examples/challenges/rotate-ring.json
```

## Collect each mailbox once

Each delivery overwrites one mailbox. For every requested key, return its current payload and presence bit, then clear the mailbox. Deliver `4` to D and `8` to I, then request I, D, I, J. The first two reads return `8` and `4` with presence true. The last two return `-` with presence false because I was collected and J was empty from the start. A delivered `-` has presence true until collected. [Readable source](collect-once.ra) · [TARDIS source](collect-once.tq) · [Input](collect-once.json)

```sh
ra-compile examples/challenges/collect-once.ra -o collect.tqc
ra-run collect.tqc --model "$QWEN_MODEL" --prompt-file examples/challenges/collect-once.json
```

The same commands accept the linked `.tq` sources at compile time. The program supplies the operation sequence, and the JSON data supplies the deliveries and ordered keys. Frozen Qwen block 19 head 12 routes each memory operation. The CLI returns one JSON array containing the emitted snapshots. [Python reference](latent_memory.py) · [Memory backend](../../src/residual_assembly/backends/qwen35/latent_memory.py)

To verify the programs against the Python reference on a local checkpoint, run `RA_MEMORY_CHECKPOINT="$QWEN_MODEL" python -m unittest discover -s tests -p test_memory_programs.py`. The live check compares output vectors, presence bits, and the entire final bank.
