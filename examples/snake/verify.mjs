import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const file = new URL("./composition.jsonl", import.meta.url);
const rows = readFileSync(file, "utf8").trim().split("\n").map(line => JSON.parse(line));
const stage = name => rows.filter(row => row.stage === name);
assert.equal(stage("complete").length, 1, "incomplete run");
const gates = stage("gate");
assert.deepEqual(gates.map(row => row.rails), ["DIJ", "KMD", "DII"]);
for (const { scores } of gates.slice(0, 2)) {
  assert.deepEqual(scores.map(([a, b]) => Math.sign(b - a)), [1, -1, -1, -1]);
}
assert.equal(gates[2].scores[3][0], gates[2].scores[3][1]);
assert.deepEqual(stage("rule110")[0].observed, [0, 1, 1, 1, 0, 1, 1, 0]);
let ring = [0, 0, 1, 1, 0];
assert.equal(stage("ring").length, 3);
for (const {bits} of stage("ring")) {
  const table = [0, 1, 1, 1, 0, 1, 1, 0];
  ring = ring.map((c, i) => table[4*ring[(i+4)%5] + 2*c + ring[(i+1)%5]]);
  assert.deepEqual(bits, ring);
}
assert.deepEqual(stage("pickup").map(r => [r.offset, r.tested, r.positive]), [[0,255,255],[1,255,0]]);

const turns = stage("tick");
assert.deepEqual(turns.map(r => [r.case, r.observed.event, r.observed.body.at(-1)]), [
  ["feedback","MOVE","i9"], ["feedback","MOVE","i8"], ["feedback","MOVE","h8"],
  ["pickup","GROW","i9"], ["wall","DEAD","o17"], ["body","DEAD","b3"],
  ["tail","MOVE","c2"], ["win","WINS","o17"],
]);
const end = turns.at(-1).observed;
assert.equal(new Set(end.body).size, 255);
assert.equal(end.food, "-");
console.log(JSON.stringify({ticks: turns.length, forwardsPerTick: turns.map(r => r.forwards),
                            secondsPerTick: turns.map(r => r.seconds)}));

const replay = readFileSync(new URL("./replay.jsonl", import.meta.url), "utf8")
  .trim().split("\n").map(line => JSON.parse(line));
assert.deepEqual(replay.slice(0, 3).map(r => [r.state.event, r.state.body.join(" "), r.closed]), [
  ["MOVE", "l9 m9 n9", false], ["GROW", "l9 m9 n9 o9", false], ["DEAD", "l9 m9 n9 o9", true]
]);
assert.equal(replay[1].state.food, replay[2].state.food);
assert.deepEqual(replay.at(-1), {stage:"complete", forwards:960, closed:true});
console.log("Verified uninterrupted MOVE → GROW → DEAD replay.");
