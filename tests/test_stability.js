// Run: node tests/test_stability.js
const assert = require("assert");
const { createStabilizer } = require("../static/js/stability.js");
const opts = { mode: "time", holdMs: 900, frames: 4, cooldown: true };
const run = (s, keys, o = opts, step = 200, start = 0) =>
  keys.map((k, i) => s.update(k, start + i * step, o).commit).filter(Boolean);

assert.deepStrictEqual(run(createStabilizer(), Array(20).fill("okay")), ["okay"], "cooldown: once");
assert.deepStrictEqual(run(createStabilizer(), ["okay", "okay", null, "okay", "okay", null]), [], "flicker never commits");
const s = createStabilizer();
assert.deepStrictEqual(run(s, [...Array(8).fill("okay"), null, ...Array(8).fill("okay")]), ["okay", "okay"], "release, hold again");
assert(run(createStabilizer(), Array(20).fill("okay"), { ...opts, cooldown: false }).length > 1, "repeats without cooldown");
assert.strictEqual(run(createStabilizer(), Array(4).fill("okay"), { ...opts, mode: "frames" }, 100).length, 1, "frame mode");
assert.deepStrictEqual(run(createStabilizer(), ["okay", "okay"], opts, 5000), [], "stale gap resets");
console.log("stability ok");
