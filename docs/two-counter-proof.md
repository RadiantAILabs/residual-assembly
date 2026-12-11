# Universality of the two-counter executor

**Theorem.** Assume the frozen Qwen digit operation deterministically returns the values measured on all 40 inputs. Give the executor growable external digit buffers and arbitrarily many clock steps. For every finite deterministic two-counter program, the executor preserves the values of both counters, the active instruction, and halting. Under an effective encoding of inputs and outputs, this makes the composed executor Turing complete.

The host stores and streams digits, wires together the operations for a fixed program, provides the clock, and recognizes the halt bit. Qwen computes the digit updates, zero tests, and branch bits. The claim concerns this storage interface and executor. A fixed-size register bank has a different capacity bound.

## The finite premise

One call takes a decimal digit $d$, a direction, and an incoming bit $c$. Qwen greedily emits two digits $h$ and $l$ for a short arithmetic expression. The prefix digit 2 keeps the result two digits wide even at a carry or borrow boundary. A second expression produces the outgoing bit $f$.

| Operation | Example first expression | Second expression | Returned identity |
|---|---|---|---|
| Add | `29+1=` emits `30` | `3-2=` emits `1` | $d+c=l+10f$ |
| Subtract | `20-1=` emits `19` | `2-1=` emits `1` | $d-c=l-10f$ |

The executor starts each expression with fresh model state, takes the full-vocabulary argmax for each digit, and returns $(l,f)$. The finite check covers $10$ digits, $2$ directions, and $2$ incoming bits. Each of the 40 cases satisfied its identity on the tested CPU backend. A longer counter calls the same cell more times with the same finite input domain. Recheck the identities when changing numerical backends. [Qwen digit operation](../src/residual_assembly/backends/qwen35/qwen_decimal.py)

## One clock simulates one instruction

A counter is a word of decimal digits in least-significant-first order. Extra zeros at its high end are permitted. The program counter is a vector of bits with exactly one active label. A well-formed program has valid destinations, two registers, and one halt site.

| Instruction | Effect of the active site |
|---|---|
| `INC(r, next)` | Increment register $r$ and jump to `next`. |
| `DECJZ(r, zero, positive)` | If $r=0$, jump to `zero`. Otherwise decrement $r$ and jump to `positive`. |
| `HALT` | End the run. |

**Invariant.** At the start of each clock, the two external words encode the source machine’s counters, and the active label is its current instruction.

1. **Test for zero.** Append one high zero to both words to leave room for an increment. Scan each word with initial borrow 1. Multiply each local subtraction identity by its digit’s place value and sum. The internal borrow terms cancel. The last borrow is 1 exactly when the original word represents zero. Discard the tentative result digits.
2. **Choose a branch.** On bits $x,y$, the borrow of $x-y$ is the gate $G(x,y)=(\neg x)\land y$. This gives negation as $G(x,1)$ and disjunction as $G(G(x,G(y,1)),1)$. At a decrement site with active bit $a$ and zero flag $z$, the positive branch receives $p=G(z,a)$ and the zero branch receives $G(p,a)$. An increment passes its active bit to its sole destination. Every inactive instruction sends zeros. Combining incoming bits with disjunction leaves exactly the chosen destination active, even if both branches name the same label.
3. **Update the counters.** For each register, combine its increment wires and its positive-decrement wires separately. Use the resulting bits to start an addition scan followed by a subtraction scan. At most one update is enabled. The local identities sum to the required whole-word update. Padding prevents overflow, and the zero test prevents underflow. The other register retains its value.

The initial configuration has the supplied counters and only the entry label active. The three steps preserve the invariant by induction. Every clock over finite words takes finitely many calls. With the optional observation cap omitted, execution stops exactly when the halt label becomes active. [Executor](../src/residual_assembly/backends/qwen35/counter_machine.py)

## From two counters to a Turing tape

A finite-register counter program can simulate a Turing tape using two stacks and the current tape symbol in finite control. Encode each stack as a base-$k$ integer, with nonzero digits for symbols and zero for an empty stack. Pushing and popping require multiplication by a constant, addition, and division with remainder. Repeated increments and conditional decrements implement these operations using scratch registers and a finite remainder in the control state.

Reduce a program with finitely many registers $r_i$ to two counters by choosing a distinct prime $p_i$ per register. Start scratch counter $B$ at zero and encode the registers in counter $A$ as

$$
A=\prod_i p_i^{r_i}.
$$

- **Increment register $i$.** Drain $A$ one unit at a time, adding $p_i$ units to $B$ per unit drained. Transfer $B$ back to $A$. This multiplies the encoding by $p_i$.
- **Test and decrement register $i$.** Drain $A$, counting modulo $p_i$ in finite control and accumulating the quotient in $B$. A zero remainder means $r_i>0$. Transfer the quotient back to $A$ and take the positive branch. Otherwise restore $A$ by multiplying the quotient by $p_i$ and adding the saved remainder, then take the zero branch.

Each routine terminates with $B=0$ and preserves every other register’s exponent. The finite loops compile to `INC` and `DECJZ`. An unconditional jump can use an existing instruction destination or an increment followed by a positive decrement that restores its counter. Composing these effective translations with the one-clock invariant gives the claimed simulation.

## Execution cost

Each digit call takes three dense model forwards. For padded widths $m$ and $n$, the three scans of each word cost $9(m+n)$ forwards per clock, plus the fixed control cost for that program. Both buffers grow by one digit per clock. For a fixed input width and program, work over $t$ clocks is quadratic in $t$.

Run the [transfer example](../examples/transfer.json) using the [runtime guide](../README.md). The research archive contains the measured digit table, full counter traces, and independent verifier.
