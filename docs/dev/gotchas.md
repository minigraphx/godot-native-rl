# Operational Gotchas (learned the hard way)

> Long-form companion to `CLAUDE.md`. CLAUDE.md keeps only the few daily-biting items and links
> here for the rest. Contributor-facing.

- **Three venvs:** `.venv` (Python 3.14) has `pnnx`+torch for conversion. `.venv-train` (Python
  **3.13** — torch wheels don't exist for 3.14) is the training + verification venv: SB3 2.8.0 +
  gymnasium 1.2.2 + numpy≥2, plus the optional `ray[rllib]` add-on (the RLlib backend shares this
  venv since #126 — `requirements-rllib.txt` installed on top), and it runs `export_to_ncnn.py`.
  `godot-rl` is installed `--no-deps` here (its `stable-baselines3<=2.4.0` / `gymnasium<=1.0.0` caps
  conflict with that stack; its runtime use is gymnasium-1.2-compatible). `.venv-sf` (Python 3.13)
  has SampleFactory for the SF backend only — still isolated because SF pins `gymnasium<1.0`, which
  would downgrade the rest of the stack. Keep them separate. All gitignored.
- **`onnxscript` is required** for ONNX export (torch 2.12 dynamo exporter needs it) — not pulled
  in by godot-rl automatically.
- **`.venv-train` install: `pip install -c .github/ci-constraints.txt -r requirements-train.txt`,
  then `pip install --no-deps godot-rl==0.8.2`** (and, locally, `-r requirements-rllib.txt` for the
  ray add-on). `scripts/setup_training.sh` does all of this; CI (`ci.yml`) mirrors it minus the ray
  add-on. The `-c` file now just freezes `numpy==2.4.6` + `onnx==1.21.0` for reproducibility.
  **Why `godot-rl --no-deps`:** its declared `stable-baselines3<=2.4.0` / `gymnasium<=1.0.0` caps
  conflict with the SB3 2.8.0 / gymnasium 1.2.2 / ray stack, but its actual runtime use is
  gymnasium-1.2-compatible (proven end-to-end in #126). Pulling godot-rl *with* deps would drag the
  stack back to `numpy<2`.
  **Historical (pre-#126):** the venv used to install godot-rl with deps → `stable-baselines3<=2.4.0`
  → `numpy<2.0`, which fought the onnx/ml_dtypes chain and forced an `onnx==1.17.0` / `ml-dtypes==0.4.1`
  pin hack (newer onnx referenced `ml_dtypes.float4_e2m1fn` at import time, crashing every
  `torch.onnx.export` under numpy<2). Moving godot-rl to `--no-deps` let the whole stack go `numpy≥2`
  + modern onnx, retiring that hack. **Verify an install change by import + a real export, not
  `pip --dry-run`:** after installing, run `python -c "import onnx"` (must not raise) and
  `python scripts/make_synthetic_dqn.py` (self-checks ONNX↔eager parity).
- **Do NOT pass `seed=` to `PPO()`** — godot-rl's env wrapper raises `NotImplementedError` on
  `env.seed()`. Seed via the env constructor only.
- **pnnx `inputshape` must be quoted** (`'inputshape=[1,5],[1]'`) or zsh globs the brackets. The
  second `[1]` is godot-rl's vestigial `state_ins` input — pnnx prunes it → clean `in0`/`out0`.
- **Parity tolerance is `atol=1e-2`** — torch dynamo exporter vs ncnn InnerProduct differ by
  ~1e-3 to 5e-3 in float32; argmax is stable.
- **`ncnn::Mat::total()` over-counts (SIMD padding).** `total()` is `cstep * c`, and `cstep` is aligned up
  to a 16-byte boundary, so a `w=3` output reports 4 — copying `total()` floats yields a garbage trailing
  value (and can skew argmax). `NcnnRunner` copies the logical `w*h*d` elements per channel via
  `channel(q)` instead. This was fixed for item 21 (continuous deploy made it visible); **rebuild the
  extension** (`scons ... target=template_debug` and `template_release`) on a fresh clone — `addons/godot_native_rl/bin/` is
  gitignored.
- **The bridge sets `done` at `reset_after`** (godot_rl convention) so episodes terminate and
  `ep_rew_mean` appears. Since #12 the step message ALSO carries an additive `truncated` array
  (`done` = terminated OR truncated, so stock godot_rl is untouched); OUR adapters
  (`TruncationAwareGodotEnv`) split it back into Gymnasium `terminated`/`truncated`.
- **`truncated` must follow `done`'s exact lifecycle — never clear it in `reset()` (#379).** The
  horizon fires inside `NcnnControllerCore.step()` (sets `truncated=true`, `done=true`,
  `needs_reset`), but every example agent calls `reset()` in the SAME `_physics_process` frame,
  BEFORE the Sync reads the step (agents run before the Sync in tree order, and the Sync reads on
  the next decision). So if `reset()` clears `truncated` (as it originally did), every horizon end
  reaches the wire as `truncated=[false]` — silently no-oping the whole #12 split (RLlib/PettingZoo
  then misreport every truncation as terminal, reintroducing the value-bootstrapping bias). Fix:
  `truncated` is set only by `step()` and cleared only by the Sync's paired `set_done_false()`,
  exactly like `done`. Leak-safe because `truncated=true` only ever coincides with `done=true`, and
  the Sync reads+clears both together. **Test trap the original suite fell into:** a stub agent that
  does NOT reset in-frame (the base controller's `_physics_process` only calls `step()`) can never
  reproduce this — `test_controller_core.gd` even *codified* the bug ("reset clears truncated"), and
  the socket protocol test only checked a mid-episode step. The regressions now drive a real core
  through step()+in-frame-reset() and cross a real `reset_after` horizon over the socket.
- **`class_name` is unreliable headless:** the global class registry comes from
  `.godot/global_script_class_cache.cfg`, which is gitignored and is **not** rebuilt by
  `--headless`/`--script` runs (only an editor/import pass writes it). So `extends SomeClassName`
  fails (`Could not find base class`) on a fresh clone or after moving a `class_name` file. **Use
  path-based `extends "res://addons/godot_native_rl/.../foo.gd"`** for in-repo subclasses (the reward
  terms + example agents do this); reference scripts via `preload` consts, not bare `class_name`.
  **Fresh-clone trap:** with an empty/missing `.godot/` (or right after `rm
  global_script_class_cache.cfg`), a `class_name` base still can't resolve and the parse error fires
  inside a test's `_initialize()` *before* the harness reaches `quit()`, so headless Godot **hangs
  forever** (~0% CPU; looks like a slow test). A **stale** cache (after a branch switch that moved/removed
  a `class_name` file) is just as bad — the registry points the class at its old path, so the now-current
  file reports `hides a global script class` and dependent tests fail to compile. `run_tests.sh` self-heals
  both: it **regenerates the cache fresh on every run** (`rm` + `godot --headless --editor --quit`) before
  the tests. To do it manually: run that import pass once (or open the project in the editor).
- **Godot-generated `*.gd.uid` files are gitignored** (#181) — an editor/import pass scatters one per
  script, but they're ignored, so they no longer show as untracked noise or risk an accidental commit; no
  cleanup needed. (Three `.uid` are intentionally tracked; git keeps those regardless of the ignore.)
- **macOS/Apple Silicon: never let the machine sleep during training.** Sleep suspends the headless
  Godot client → the SB3 trainer blocks forever on the dead socket (`total_timesteps` freezes, process
  ~0% CPU, no `godot` process). The Godot client now self-terminates on `read_timeout_sec` (default
  60s), but the **trainer** side still blocks — kill and re-run (resumes from checkpoint). Prevent with
  `caffeinate -is ./scripts/train_rover.sh`. The local trainer+Godot can't survive the host sleeping —
  for unattended runs use an always-on machine/CI.
- **Capture golden-inference values with blob names set** (`runner.input_blob_name = "in0"`,
  `output_blob_name = "out0"`) — a bare `NcnnRunner` binds the wrong blob and returns the `-1` error
  sentinel for every input.
- **`global_position`/`to_local()` are unreliable headless** — nodes added via `add_child` in a
  `--script` test's `_initialize()` aren't `is_inside_tree()`, so `global_position` errors
  (`Condition "!is_inside_tree()" is true`) and `to_local()` returns identity. For a child→parent-local
  conversion that doesn't need the tree use `parent.transform * child.position` (equals
  `to_local(child.global_position)` when `parent` is a direct child, and is offset-invariant — this is
  how `RoverGame.read_obstacles` stays tile-offset-safe for `ParallelArena`).
- **INT8 quantize tools are NOT in the pip `ncnn` wheel** and the static-lib build sets
  `NCNN_BUILD_TOOLS=OFF`. Build `ncnn2table`/`ncnn2int8`/`ncnnoptimize` once with
  `scripts/build_ncnn_tools.sh` (uses `NCNN_SIMPLEOCV=ON`, so no OpenCV; we use the `.npy`
  calibration path `type=1`). The static `libncnn.a` already has `NCNN_INT8=ON`, so
  `NcnnRunner` runs int8 models with no C++ changes.
- **INT8 calibration `.npy` is CHW, normalized /255** (matching `run_inference_image`); the
  `ncnn2table shape=` arg is WHC and is reversed internally. INT8 parity is an **argmax
  agreement rate** (default ≥ 0.9), NOT logit closeness — quantization drifts logits by design.
- **Launching a *training* scene headless without a trainer now times out instead of hanging** —
  `NcnnSync.connect_to_server()` gives up after `connect_timeout_sec` (default 10s, falls back to human
  controls) and `_get_dict_json_message()` quits cleanly after `read_timeout_sec` (default 60s, matches
  godot_rl) if the trainer goes silent. Override per-run with `connect_timeout=` / `read_timeout=`
  cmdline args (seconds; `<= 0` disables). To exercise a scene's spawning/obs without training, still
  prefer a smoke scene with **no `Sync` node** (e.g. `parallel_arena_smoke_scene.tscn`), or just
  `load()` the `.tscn` as a `PackedScene` without instancing it into a running tree.

## Deploy `action_repeat` must match the training cadence (locomotion)

The quadruped hurdles policy trained at `action_repeat=4` collapses under the Sync default of 8
at deploy (~4 m, zero hurdles vs ~40.9 m / 6 hurdles): motor-velocity targets held twice as long
overshoot the joint swings of a dynamic gait. The M1 walk looked as if it tolerated 8 (it still got
~21-30 m), which hid the bug until #388: at 8 the same net fell in every round, at 4 it finished the
40 m course 10 times out of 10. A weak "it moved forward" check cannot see this. Pin `action_repeat` on the Sync node of every deploy/eval
scene to the value the policy was trained with; `test_launcher_demo_contract.gd` checks it.

The same applies to round length: a 1000-frame `reset_after` rescues a net that freezes (flips between
two opposite moves). Test a deployed net on long uninterrupted rounds as well (#390, #391).

## Discrete CNN policy trajectories are not portable across CPU architectures

ncnn runs convolutions in fp16 on ARM (Apple Silicon) but fp32 on x86. For a CNN policy this drifts
the output logits by a meaningful amount (~3 on an |8| scale for the visual-chase net). A
*continuous*-control policy absorbs that (motor means shift slightly, the gait holds — see the
quadruped, which passes a behavioral check cross-platform with margin). A *discrete*-argmax policy
does not: the drift flips the argmax on a fraction of frames, and over a long rollout the categorical
trajectory diverges completely — visual-chase catches 9–11/3600 frames locally on ARM but 0 on x86 CI
with the identical net and seed. So do NOT gate CI on a discrete CNN policy's full-trajectory outcome.
Gate on per-frame correctness instead: a golden test over fixed frames asserting argmax, with only
probes whose top-2 logit gap exceeds the cross-platform drift (>= 3) baked. Cover the live wiring with
an integration smoke (model loads, runs through the image route, emits varied actions). The
trajectory/catch-count is a real result — report it in docs as a locally-measured number, not a gate.

## A gait that plateaus may be missing information, not training (#392)

The hexapod finished ~40% of rounds, and 4M more PPO steps changed nothing. Logging its posture in the
second before each fall showed why: it drifted 20-60 degrees off course, then rolled over sideways.
- `dir_to_finish()` and `torso_up()` were in WORLD axes, so the policy could not see its own heading.
  Express goal direction and tilt in the body's axes.
- Hinge legs that only swing forward/back cannot catch a sideways tip. A wide stance can.
- The ground ended exactly at the finish line, so some falls "at 39 m" were steps off the edge. Extend
  the ground past any finish.
With these fixed, 500k steps from the old net beat everything before. Trace the failures first.

## Multiple articulated ragdolls in one Jolt physics space interfere

A single code-built quadruped/hexapod walks ~21 m solo (even at a large lane X offset). But putting
three of them in ONE shared Jolt space (3 × ~14 bodies + joints) makes every gait collapse to ~5 m
or stall — the articulated bodies contend for the solver's iteration budget, not collision (it
happens at 20 m lane spacing too). So a live side-by-side "race" of several ragdrolls is unstable.
The #60 M4 race instead runs each creature SEQUENTIALLY in clean solo physics (model-swap between
phases) and presents a leaderboard — robust, and each distance is the creature's true reach. If you
ever need simultaneous articulated agents, raise the physics solver iterations/substeps first and
verify each agent still matches its solo behaviour.

## A raw `std::thread`'s `call_deferred` is not flushed under SceneTree `--script` on macOS mono

`NcnnRunner.run_inference_async` runs the forward pass on a worker thread and marshals the result
back to the main thread. A bare GDScript `Thread` doing `call_deferred` **is** flushed under a
`--script` SceneTree on macOS mono 4.5.1 (verified), but the extension's raw C++ `std::thread`
calling `callable_mp(...).call_deferred()` reliably is **not** — so `inference_completed` never fired
and `test_async_inference` timed out 5/5 on the dev Mac mini (#222), while Linux CI completed it fine.
Fix (#222): the runner publishes the worker result through an atomic flag and **delivers it on the
main thread** — automatically every frame via its own `_process` when in the tree (the deploy path,
since controllers `add_child` the runner), and via a new public **`poll()`** for out-of-tree /
headless callers (the `--script` test calls `_runner.poll()` each frame). The old `call_deferred`
stays as a best-effort nudge; an atomic exchange makes delivery single-shot regardless of which drain
site fires first. Lesson: don't rely on a non-Godot worker thread's deferred call being flushed in
every host; drain on the main thread you control.

## ncnn's from-memory model load ALIASES the source buffer (use-after-free)

ncnn's `ModelBinFromDataReader` prefers `DataReaderFromMemory::reference()`, so a `Net` loaded
via ncnn's own memory reader keeps weight `Mat`s **pointing into the caller's bin buffer**
instead of copying. Any caller whose buffer was a local (`FileAccess.get_file_as_bytes` into a
var, or a freshly built candidate bin) had dangling weights the moment it went out of scope —
outputs corrupt **nondeterministically** when the freed block is reused. `NcnnCrowdController`
and `NcnnLODRunner` were affected in production; the 2D/3D controllers survived only because
their `_last_bin_bytes` member happened to pin the buffer. Surfaced by the ES trainer's
round-trip golden (#131): identical back-to-back runs printed different forward passes. Fix:
`load_model_from_buffers` copies the bin bytes into a runner-owned `std::vector` (declared
BEFORE `net_`, so the net and its aliasing Mats tear down first in `~NcnnRunner`) and feeds
`DataReaderFromMemory` that private copy — the aliased memory now lives exactly as long as the
net. Two rejected fixes, for the record: retaining the caller's `PackedByteArray` as a member
re-created the hazard via member destruction order (declared after `net_` → destroyed first);
a `reference()`-less `DataReader` subclass forced a copy elegantly but **doesn't link on iOS**
(ncnn is built without RTTI there — `typeinfo for ncnn::DataReader` is undefined, so never
subclass ncnn classes in the extension). Lesson: never assume a from-memory model load copied
its input — check the reader for zero-copy `reference()` support, and pin the source to the
consumer's lifetime, minding member destruction order.

**The same aliasing bites the PYTHON binding (#378):** `ncnn.Mat(numpy_array)` wraps the numpy
buffer zero-copy, and `Extractor` execution is LAZY — the graph runs at `extract()`, not at
`input()`. Passing temporaries (`ex.input("in1", ncnn.Mat(h.copy()))`) frees each buffer
immediately; the allocator then reuses in1's dead block for in2's same-size temp, so the LSTM
read the CELL data as the hidden state. Symptom was a convincing decoy: single-step/zero-state
parity EXACT (freed memory still held the zeros), multi-step carried-state parity "failing" at
0.3 — looking exactly like a converter bug. The deploy extension was never wrong; three layers
of ncnn source read clean before the verifier itself was suspected. Fix: bind every input Mat
to a named variable that stays referenced until after ALL `extract()` calls
(`scripts/export_recurrent_ppo.py`, `scripts/make_synthetic_lstm.py`). Lesson: when a
verifier disagrees with a runtime you've source-audited, audit the verifier's memory lifetimes
— and never hand `ncnn.Mat` a temporary.

## Position-based rewards must use TILE-LOCAL coordinates under ParallelArena

`ParallelArena` isolates the N training worlds spatially — it tiles them hundreds of units apart on
the XZ grid. So a body's **global** position carries its tile offset. Any reward/termination term that
reads an *absolute position* (not a velocity or a relative distance) is therefore wrong on every tile
but the first. This stalled the quadruped **hurdles** training dead for five retrains: the lateral-lane
penalty and the hurdle-Z clear check read global torso X/Z, so 7 of 8 tiled creatures were
constant-maxed on the lane penalty for their *tile offset* (not real drift) and mis-counted clears —
collapsing every run to a flat `ep_rew_mean ≈ -12.6`. The *walk* reward never hit this because it's
velocity-based (offset-invariant), which is exactly why walk always trained and hurdles never did.
Fix: a tile-local accessor — `QuadrupedGame.torso_local_pos()` returns the torso position relative to
its own world origin (the torso is a direct child of the game node). With it, the warm-started walker
went from -12.6 to +104 on the first rollout. **Rule: in a reward/terminal, only ever use velocities,
*relative* distances (finish offset cancels), or explicitly tile-local positions — never a raw global
position.** `distance()`/`dir_to_finish()` are fine (torso and finish share the offset, it cancels).

## Browsers eat the Escape key — a web export can't use Escape for "back to menu"

On a Godot **web/WASM** export the browser reserves the **Escape** key (it exits fullscreen /
pointer-lock), so the `keydown` usually never reaches the engine — an Escape-only "return to the
launcher" silently does nothing in the browser (it works fine on desktop). Same story for any
browser-reserved key (Backspace navigates history, etc.). Fix: give every demo an **on-screen
button** (mouse/touch reaches Godot `Control` nodes everywhere), keeping the Escape keybind as a
desktop convenience. The examples ship this via the `demo_nav` autoload (`examples/demo_nav.gd`),
which builds an always-on-top "Menu" button on a high `CanvasLayer` — present on every scene without
per-scene wiring, hidden on the launcher, `focus_mode = FOCUS_NONE` so it never steals the demo's
keyboard input. Lesson: never rely on a keyboard-only escape hatch for web; provide a clickable one.

## `gh pr`/`gh issue` burn the GraphQL quota — prefer REST for PR automation

`gh pr`, `gh issue`, and `gh repo` subcommands hit GitHub's **GraphQL** API (a 5000-points/hr bucket,
separate from REST's 5000/hr). Tight CI-watch loops exhaust it fast: an
`until gh pr checks N; do sleep 60; done` watcher calls GraphQL ~18× per PR (×2 if the loop greps the
output twice), and several concurrent watchers + parallel agents drain it to 0 — after which every
`gh pr view/checks/merge` fails with `API rate limit already exceeded`. `gh api rate_limit` (free,
uncounted) shows which bucket is empty; REST usually still has full budget.

**Rules:**
- Watch + merge PRs over **REST**, not GraphQL. REST equivalents: `gh api repos/$R/pulls/N`
  (view), `gh api repos/$R/commits/$SHA/check-runs` (CI status), `gh api -X PUT
  repos/$R/pulls/N/merge -f merge_method=merge` (merge), `gh api -X DELETE
  repos/$R/git/refs/heads/$BRANCH` (delete branch). `gh run watch <id>` is also REST.
- Don't poll every 60s — CI here takes ~18 min, so sleep first, then check at a 2–3 min cadence,
  one call per poll. Run **one** watcher at a time.
- Use the helper: **`scripts/dev/pr_merge_when_green.sh <PR#>`** — REST-only "merge on green"
  (rate_limit-guarded, ~2 REST calls/poll). `--dry-run` to check without merging.
- **Docs-only PRs skip CI.** `.github/workflows/ci.yml` has `paths-ignore: ['**.md', 'docs/**']`,
  so a change touching only docs creates no check-runs. `pr_merge_when_green.sh` would otherwise wait
  for checks that never appear (40-min timeout) — pass `--no-ci-wait` (alias `--docs`) to merge such
  a PR as soon as it is mergeable. Any code/build/workflow change still runs the full matrix.

## Ray cloudpickles `__main__` functions BY VALUE — module globals are per-function copies

`ray.tune.registry.register_env` (and RLlib config functions like `policy_mapping_fn`) are
serialized with **cloudpickle**, which pickles functions defined in `__main__` **by value** —
including a private copy of every module-level global they reference. So an env-creator that fills
a module-level registry dict at env construction, and a `policy_mapping_fn` that reads that same
dict, silently get **two different dicts**: the env fills its copy, the mapping fn reads its own
(empty) copy. Bit live on #123 (`agent 0 missing from AGENT_POLICY_REGISTRY {}`) even with
`num_env_runners=0` — same process, still copied at pickle time.

**Rule:** never pass runtime-discovered state between ray-registered functions through module
globals. Encode it in the data that already flows between them — the #123 fix renames the
PettingZoo agents to `<policy>_<index>` so the `policy_mapping_fn` is a pure string parse over
the agent id (the canonical PettingZoo convention); alternatively ship state inside `env_config`
when it's known up front, or through a file as a last resort.
