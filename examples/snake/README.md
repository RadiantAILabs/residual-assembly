# Snake on a 15×17 grid

## Play the 15×17 arcade

From the checkout root with the Qwen dependencies installed, run:

```sh
python examples/snake/play.py
```

Open [the game](http://127.0.0.1:8768/). It advances once per second; use the arrow keys or on-screen buttons to steer. The glyph board starts near the center with random food. The inspector shows the input and output registers for the latest completed turn. The highlighted arrow records your last press, even while later ticks continue automatically. After the game ends, press Enter or select Play again.

The arcade constructs a small Qwen3.5 logic unit locally. Its MLP weights implement Boolean operations with greedy two-symbol readout. The `on tick:` block in `snake.ra` applies these gates to external board registers in parallel to compute heading, movement, collisions, length and body ages. The host wires neighboring cells, renders the resulting registers, and supplies the food draw using the OS random source. A filled board ends the game. [Arcade program](snake.ra) · [Game checks](test_arcade.py)

## Compile a turn program

The browser compiles [snake.ra](snake.ra) at startup. To inspect the instructions, replay a fixed input, or play a saved plan, run the following from the repository root with Residual Assembly and its Qwen dependencies installed.

```sh
ra-compile examples/snake/snake.ra --inspect
ra-compile examples/snake/snake.ra -o /tmp/snake.tqc
ra-run /tmp/snake.tqc --prompt-file examples/snake/turns.txt
python examples/snake/play.py --program /tmp/snake.tqc
```

The first four input lines are the board size, body from tail to head, heading, and food cell. Each remaining line specifies one steering key. The supplied replay moves the head to `i9`, `i8`, and `h8`. Replays that eat food use the same random respawn as the browser. Each turn consumes the previous registers and a key. The program computes the new heading, head and body, length, and event flags. The host displays these results and supplies the next input. [Grid schedules and operators](../../docs/readable-bindings.md#grid-ticks)

## Replay with pretrained weights

The same [15×17 Snake program](snake.ra) can run its Boolean logic through layer 19, head 12 of the pretrained checkpoint. With the chosen encoding, the head gives a NOR result on all four input pairs. The runner composes that operation into the game's gates. The host encodes operands, reads the attention decision, wires the gates, stores the board and draws new food. The demonstration video in the main README uses the faster compact arcade.

### Reproduce the three-turn game

Run these commands from the repository root on Linux. The measured environment used Python 3.12, PyTorch 2.10.0+cu126, Transformers 5.21.0, BF16 eager attention and four CPU threads on a 32 GB machine. Install the project and download the pinned checkpoint once. If you already have it, point `QWEN_MODEL` at its absolute path and run the hash check.

```sh
python -m pip install '.[qwen]'
export QWEN_MODEL="$HOME/models/Qwen3.5-4B-Base"
hf download Qwen/Qwen3.5-4B-Base --revision 1001bb4d826a52d1f399e183466143f4da7b741b --local-dir "$QWEN_MODEL"
manifest="$PWD/examples/snake/checkpoint.sha256"
(cd "$QWEN_MODEL" && sha256sum --check "$manifest")
```

The four hashes cover both weight shards, the config and the tokenizer. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B-Base/tree/1001bb4d826a52d1f399e183466143f4da7b741b)

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
ra-compile examples/snake/snake.ra -o /tmp/snake.tqc
ra-run /tmp/snake.tqc --model "$QWEN_MODEL" --prompt-file examples/snake/wall-replay.txt
```

Each of the three right presses consumes the previous live board. Expect `MOVE` to n9, `GROW` at o9 and `DEAD` on the wall. The final turn reports `"closed": true`. The measured replay used 960 forwards. The food drawn after growth can vary. Allow about five minutes at the measured 103 seconds per turn. To try another game, replace the [input file](wall-replay.txt) with four board lines followed by one steering key per line. [Recorded replay](replay.jsonl)

To use the same checkpoint in the browser, launch the existing arcade with `python examples/snake/play.py --model "$QWEN_MODEL"`. Each move waits for the checkpoint to finish the tick.

### Reproduce the gate and board checks

In the same shell, run the validation script. It executes the model, checks the results as it goes and prints a JSON record for each stage. The last record reports `"stage": "complete"` and 2,653 forwards on the tested configuration.

```sh
python examples/snake/validate_gates.py "$QWEN_MODEL" examples/snake/snake.ra
```

Two symbol encodings passed all four NOR inputs. A control that used the same symbol for both one-bits tied at input 11. The tested game encoding passed all eight Rule 110 neighborhoods, 510 pickup decisions and eight full game ticks, including a full-board win. [Recorded validation](composition.jsonl)

To check the saved outputs offline, run the verifier with Node.js 20 or later.

```sh
node examples/snake/verify.mjs
```
