// Hold-to-commit filter: a sign is committed only after it stays steady, so
// stray hand motion never reaches the transcript.
(function (root) {
  function createStabilizer() {
    let key = null, since = 0, last = 0, frames = 0, done = false;
    return {
      reset() { key = null; done = false; },
      // opts: { mode: "time" | "frames", holdMs, frames, cooldown }
      update(next, now, opts) {
        if (next !== key || now - last > 3000) { key = next; since = now; frames = 0; done = false; }
        last = now;
        if (!key) return { progress: 0, commit: null };
        frames += 1;
        if (done) return { progress: 1, commit: null };
        const progress = opts.mode === "frames"
          ? frames / opts.frames
          // at least 2 frames, so one late response cannot fill the bar
          : Math.min((now - since) / opts.holdMs, frames / 2);
        if (progress < 1) return { progress, commit: null };
        if (opts.cooldown) done = true; else { since = now; frames = 0; }
        return { progress: 1, commit: key };
      },
    };
  }
  if (typeof module !== "undefined") module.exports = { createStabilizer };
  else root.createStabilizer = createStabilizer;
})(this);
