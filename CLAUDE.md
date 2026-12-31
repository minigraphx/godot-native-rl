# Godot Native RL — Project Memory

## What this is

A GDExtension-based reinforcement-learning framework for Godot 4.5+ that uses Tencent's **ncnn**
for native inference (statically linked C++, **no C#/.NET, no external runtime**). It speaks the
`godot_rl_agents` wire protocol for training, so you train with the stock `godot-rl` Python package
and deploy with native ncnn — on mobile, web, console, desktop, and edge.

**Positioning (north star):** focused superiority first (be clearly better at deployment), then
godot_rl feature parity, then Unity ML-Agents parity (long-term stretch). Strategy: start as a
complement to godot_rl, grow toward full replacement.

## Current state (working, on `main`)

Full train → convert → deploy loop works end-to-end (headless CI tests). All four examples have
standalone headless-compatible play scenes; trained inference is available for chase, rover,
multi-policy hide & seek, and BallChase. Reusable library in
`addons/godot_native_rl/` (`sync.gd`/`NcnnSync`, `controllers/`, `reward/`, `sensors/` (+ drop-in `scenes/`; incl. `EntitySensor2D/3D` — #46 M1 variable-length entity obs block: up to N nearest entities as `[N*F zero-padded][N presence flags]`, pure `EntityObsMath`, for the attention encoder; and `GoalSensor` — #386 dimension-agnostic `num_goals`-wide one-hot of the current goal (pure `GoalMath.one_hot`) for goal-conditioned policies),
`training/`, `net/`, `camera/` (cosmetic drop-in framing cameras: `OrbitCamera` for the 3D demos #265; `FitCamera2D` centers + zoom-fits the 2D demos in a resizable window #272 — both inert headless, never touch obs/actions), `debug/` (F3 `PolicyDebugOverlay` #49; `DemoLegend` #229 — drop-in per-scene legend naming the agent/goal + a native-ncnn footer, F3 hint only when the overlay actually runs in this build; `RoundHud` #393 — drop-in round number + countdown + why the last round ended, watches `n_steps`, optional duck-typed `get_round_limit()`/`get_round_outcome()`), `script_templates/` (controller scaffold, auto-installed on plugin enable)); C++ GDExtension at repo root (`src/ncnn_runner.{h,cpp}`). Examples:
`chase_the_target` (2D, + `chase_crowd.tscn` batched shared-policy crowd via `run_inference_batch` + `NcnnCrowdController`), `seek_target` (2D seek-goal/avoid-patrolling-hazard — the `RelativePositionSensor2D` worked example, #38: the ENTIRE obs is one drop-in sensor (goal + hazard slots, 6 floats — unit dir + distance per target, `collect_sensors()` auto-discovery, zero hand-coded obs); the shipped net is the FIRST example trained entirely in-engine — `seek_es_train_parallel.tscn`, sep-CMA-ES, no Python in the loop; also added `object_paths: Array[NodePath]` to both RelativePositionSensors because an exported typed NODE array in a hand-authored .tscn does NOT resolve at runtime instantiation — gotcha), `rover_3d` (3D), `hide_and_seek` (2D self-play), `ball_chase` (2D continuous-control / SAC), `fly_by` (3D continuous-control / PPO, ships the #64 DiagGaussian-sampling demo; play scene renders the goals as glowing checkpoint orbs with the current target highlighted — `fly_by_markers.gd`, cosmetic-only so the sim stays headless — so it's clear what the plane is flying toward, #229), `quadruped_walk` (3D continuous-control locomotion — code-built 8-hinge-joint articulated quadruped on the **Jolt** backend; #60 M1 done: ships a trained PPO ncnn net that walks the full **40m course to the finish** (finish-reach goal + long episodes via `game.reached_finish()` + a gated `finish_bonus`; the old ~21m was the episode timeout, not the gait), deployed in `quadruped_walk_track.tscn`, + a 500k/2.5M/6M learning-stage spread in `models/stages/`, behavioral + golden regressions; **M2 done**: hurdles — 6 forward closeness rays (35-dim obs), clear-hurdle bonus, flat→single→low→race game-side curriculum, the shipped net **clears 6/6 hurdles IN-LANE** (goes OVER them, not beside) over the full ~40m in `quadruped_hurdles_track.tscn` — warm-started from the finish-reaching walker (`--init_from`, 29→35 input padding) + entropy. Hurdles are **perception-only by design** (StaticBody on collision layer 2, `mask=0` — the closeness RaycastSensor reads them, the creature never physically collides), so #277 was a **cosmetic** fix: deploy hurdles render as low, bright, clearly-ascending athletic-hurdle gates the trotting gait visibly clears (decoupled visual in `hurdle_track._make_hurdle_visual`), instead of full-height boxes the (non-colliding) creature appeared to run THROUGH — the invisible sensor/collision box stays at the trained height so the net is byte-identical (no retrain; 40.88m / 6/6 unchanged). The earlier net that REWARD-HACKED by running BESIDE the hurdles is kept as a teaching showcase (`quadruped_hurdles_bypass.ncnn` / `quadruped_hurdles_bypass_track.tscn`). The fix that cracked training: the lateral-lane penalty + clear check MUST use TILE-LOCAL position (`game.torso_local_pos()`) — global position read the ParallelArena tile offset, constant-maxing the penalty on every tile but the first → a flat -12.6 collapse (gotcha). Deploy scenes pin `action_repeat = 4` to the training cadence — at the default 8 the gait collapses (the walk track + race missed this until #388: same net, 0/10 finishes at 8 vs 10/10 at 4; now guarded by `test_launcher_demo_contract.gd`); **M3 morphologies done**: a 6-leg **hexapod** (`HexapodBuilder`, 12 joints / 39-dim obs / 12 motors) reusing the same game+agent made leg-count-agnostic — the quadruped's v3 reward transfers, the trained hexapod **reaches the 40m finish in over 90% of rounds** (#392: it was ~40%, and 4M more PPO steps did not help — the fix was the setup: finish direction + tilt in the TORSO's axes so it can see its heading, a wide stance, `start_yaw_jitter` in training, and ground past the finish line) in `hexapod_walk_track.tscn`, behavioral + golden regressions; **M4 the generation race done**: `quadruped_race.tscn` — ONE creature runs the committed 500k/2.5M/6M generation nets in turn (auto model-swap, clean solo physics) onto a leaderboard (`sequential_race.gd`, pure `race_math.gd` ranking); a prominent HUD banner names the live generation, its (N/3) position, current reach + a countdown to the auto-switch (`format_now`/`countdown_seconds`) so the cycling is unmistakable; learning-arc regression (6M ~39m out-distances 500k ~5m by >=12m at the trained cadence); no training run. Sequential not side-by-side because multiple articulated ragdolls in one Jolt space collapse — gotcha documented), `coop_collect` (2D cooperative multi-agent shared-team-reward env — #30 MA-POCA: M1 env foundation + parameter-sharing baseline; **M2 done**: single-file MA-POCA trainer `scripts/train_coop_mapoca.py` — shared decentralized actor + centralized attention critic over the whole team's obs + per-agent leave-one-out counterfactual baseline; trained 1.5M-step actor collects 4/4 items cooperatively under ncnn, behavioral + golden regressions; the trainer asserts world-major team grouping at runtime via the shared-reward invariant; **M3 done**: posthumous credit — `early_finish` 'bank and leave' env variant (per-active-agent step penalty makes collect-then-bank optimal; agent appends an active flag → 17-dim obs), `--early-finish` masks banked agents' inert steps out of the actor loss while their pre-bank steps keep advantage from the team's later return; trained actor collects 3/4 and an agent banks), `3dball` (Unity 3DBall parity — tilting-platform ball balance, 2 continuous actions, trained net balances 1800 frames/0 falls, #47), `gridworld` (Unity GridWorld parity + the GridSensor2D worked example — 8×8 grid, 5 discrete actions, 52-dim obs, #48; also the **action-masking** worked example (#385): the agent emits `get_action_mask()` masking off-grid moves, deployed with **native masked ncnn inference** (`ActionDecode` `-6e4` sentinel before argmax) — the deploy net is UNCHANGED (masking is decode-side, no retrain; proven load-bearing by `gridworld_masked_scene.tscn`: 0 masked actions over 233 decisions, 43 goals) and the MaskablePPO masked-training path is guarded-smoked), `go_to_goal` (goal-conditioned reach, #386: 3 targets, exactly one signaled per episode via a `GoalSensor` one-hot — ONE net reaches whichever is signaled, 12-dim obs (9 `RelativePositionSensor2D` + 3 goal one-hot), 5 discrete, stock SB3 PPO since the goal is just obs; the **goal-blind ablation** proves the signal is load-bearing — one uninterrupted 5400-frame round over five seeds: 40–53 goals with the signal, 0–7 for the SAME net with its goal channel zeroed; retrained to 1.5M steps in #390 because the first 300k net froze whenever target 3 was signaled, hidden by the 1000-frame reset; deploys with sampled actions — argmax still freezes in some long rounds; two always-on regressions assert the contrast, mirroring the #378 memory-chase ablation), `sorter` (#46 M2: variable-count numbered tiles visited in ascending order — the attention encoder's toy task; obs = `EntitySensor2D` block `[6*4 entities][6 presence flags]`, scripted-expert smoke. **M2 torch side done** (#258): `scripts/attention_encoder.py` — a torch masked-multi-head-self-attention encoder numerically identical to the #307 ncnn-verified pure-Python replica (`encoder_forward`), so it exports byte-for-byte through the direct `attention_policy_layers` writer; `scripts/train_sorter_cleanrl.py`/`train_sorter.sh` train it with CleanRL PPO over the 8-world `sorter_train_parallel.tscn`. The export-parity spike (`scripts/spike_attention_ncnn.py`) confirms torch↔ncnn parity ~7e-5 (argmax exact) and records the **pnnx-emission verdict: `pnnx-decomposed`** (pnnx has no MHA to fuse from a hand-built module) → the **direct hand-written export is the deploy path**, not ONNX/pnnx. fp16-safe `-6e4` mask + per-head `1/√d` scale are load-bearing (train/deploy diverge otherwise). Guarded CleanRL trainer smoke in `run_tests.sh`. **M3 done** (#259): the same encoder wraps as an SB3 `BaseFeaturesExtractor` (`scripts/attention_features_extractor.py`) + an SB3 PPO trainer (`scripts/train_sorter_sb3.py`/`train_sorter_sb3.sh`) — with `net_arch=[]` the policy's `action_net` is a single linear head, so the deploy actor is `encoder → head` (the identical M2 export contract) and both backends emit the same-shape ncnn graph. A deterministic SB3→ncnn export-parity unit test (no Godot) gates it (atol 1e-2, argmax exact); the SB3 trainer is proven end-to-end manually, not wired as a redundant Godot smoke (the M2 CleanRL smoke already covers env→encoder→export; SB3's `train_chase.py` isn't smoked either). **M4 done** (#260): the deployed trained net + behavioral regression. **Key finding: vanilla PPO STALLS on the Sorter's sparse strict-ordering reward** (the +1 fires only on a correct-*order* visit; two independent runs — ent_coef 0.01 to 375k and 0.05 to 166k — stayed flat at the random baseline / negative per-step reward). So the shipped net is **behavior-cloned from the scripted expert** (which reliably solves) using the SAME attention encoder: `sorter_expert_agent.gd` + `record_sorter_demos.tscn` record demos; `scripts/train_sorter_bc.py` BC-trains the AttentionEncoder + head (train_acc ~0.83) and exports via the M2 direct exporter. Deployed in `test/integration/sorter_trained_scene.tscn` (needs a `Sync` node in the scene to drive inference — the controller enum is `{INHERIT,HUMAN,TRAINING,NCNN_INFERENCE}` so the deploy agent is `control_mode=3`, gotcha): under ncnn it solves **7 episodes / 33 correct vs 5 wrong-order visits** in 2400 frames. Large demos gitignored (regen via the record scene). #46 checkbox-3 parity is covered by the #307 `test_attention_golden_inference.gd`; this is checkbox-4), `visual_chase` (the chase task through PIXELS ONLY — code-rasterized 36×36×3 `camera_2d` obs → SB3 NatureCNN, trains fully headless; deploys via the item-36 image route `get_inference_image()` → `run_inference_image`, its first trained consumer; TorchScript→ncnn conv export, #35). **Grayscale image deploy (#36):** `run_inference_image(img, normalize, grayscale=false)` gained a 1-channel `PIXEL_GRAY`/`FORMAT_L8` path; `NcnnControllerCore` auto-detects it from an `L8` frame (a grayscale `CameraSensor` captures `L8`), so a 1-channel-trained policy deploys with no new flag — golden-gated by `test_image_inference_gray_golden.gd` (`make_synthetic_cnn.py --grayscale`). The live-render capture path (`viewport.get_texture().get_image()`, unreachable headless) is verified by `test/integration/camera_render_check.tscn` under `xvfb-run` (not in headless CI by design). Wire protocol is
godot_rl v0.8.2-compatible; since #12 the step message ALSO carries an additive `truncated`
array (horizon ends via `reset_after` = truncation; agent-set `done` = terminal; `done` stays =
term OR trunc so stock godot_rl is untouched) — consumed by OUR adapters via
`scripts/godot_env_truncation.TruncationAwareGodotEnv` (PettingZoo `GodotParallelEnv` + the RLlib
`GodotRLlibEnv`). **#379: `truncated` must follow `done`'s lifecycle** — `NcnnControllerCore.reset()`
must NOT clear it (agents reset in the SAME frame the horizon fires, before the Sync reads), else
every horizon reaches the wire as `truncated=[false]` and the split silently no-ops; cleared only by
the Sync's paired `set_done_false()` (see gotchas.md). **Upstream compatibility pin (checked 2026-07-13):** godot-rl 0.8.2 is the
latest PyPI release (2025-02-25); upstream main is protocol-compatible through commit `207b6f4`
(2026-06-13) — its `godot_env.py` still collapses both flags into `done` (the `TODO update API to
term, trunc` stands; no upstream PR exists). Re-check the pin when bumping godot-rl.
**Architecture + data flow + deploy contract:
[docs/dev/DEVELOPMENT.md](docs/dev/DEVELOPMENT.md).**

## Key commands

- **Build the extension:** `scons platform=macos arch=arm64 target=template_debug` (see README for other platforms). Project minimum is **Godot 4.5**; developed/tested on both 4.5 and 4.6 (e.g. `/opt/homebrew/bin/godot-mono` is 4.5.1). Set `GODOT=` to pick the binary for `run_tests.sh`.
- **Build the extension (web/WASM):** `source ~/emsdk/emsdk_env.sh && scripts/cross/build_web.sh` (single-threaded; needs emsdk 3.1.64). No COOP/COEP headers required at deploy — see `docs/dev/building.md`. Model `*.ncnn.param`/`*.ncnn.bin` are auto-packed into exports by the enabled addon's `EditorExportPlugin` (`addons/godot_native_rl/export/`), EXCEPT under the skip roots from the `godot_native_rl/export/skip_roots` ProjectSetting (addon default: `res://test` only; THIS repo also prunes its scratch root `res://models` — downstream users' `res://models` is deploy content and stays packed, #337; pruned files are push_warning'd at export). Without the plugin, set an `include_filter` by hand. (Raw data files the Godot exporter skips otherwise — affects all platforms.)
- **Publish the web demo (GitHub Pages):** `.github/workflows/deploy-web-demo.yml` — builds the
  wasm extension, exports the examples project with the committed `Web` preset (headless Godot +
  export templates), and deploys to Pages on pushes to `main` touching examples/addons/src (or
  `workflow_dispatch`). Live at https://minigraphx.github.io/godot-native-rl/ (one-time: Settings
  → Pages → Source: GitHub Actions). PRs touching the workflow/preset/project.godot run
  build+export only, no deploy. Append `?debug` to the page URL for an on-page console (Eruda via
  the preset's `html/head_include`; buffers console+errors from the first instant, so boot
  failures are visible on mobile with no USB inspector).
- **Cut a release:** bump `addons/godot_native_rl/plugin.cfg` `version=`, then `git tag vX.Y.Z &&
  git push origin vX.Y.Z` → `.github/workflows/release.yml` builds all platforms, **runtime/symbol-validates
  each binary** (shared `validate-binaries.yml`, also used by `cross-build.yml`; publish is gated on it),
  assembles the addon + examples zips, smoke-tests the packaged addon, and publishes a GitHub Release. Then
  update the Asset Library entry by hand (`Custom` download → the addon-zip URL + sha256). Full
  runbook: [docs/dev/RELEASING.md](docs/dev/RELEASING.md).
- **Run all tests:** `./test/run_tests.sh` — headless GDScript unit tests + Python protocol test +
  inference smoke + trained-chase + golden regression + rover-3D smoke + Python helper tests. Must be
  green before merge. (`run_tests.sh` now **regenerates the script-class cache fresh on every run**
  — `rm` + a `--headless --editor --quit` import pass — so it self-heals both a *missing* cache (fresh
  clone) and a *stale* one (after a branch switch that moved/removed a `class_name` file); you no longer
  need to `rm` it manually. See the fresh-clone trap below.)
- **CI:** `.github/workflows/ci.yml` runs on PRs/pushes to `main`. A `build` job compiles the
  GDExtension once (godot-cpp `4.5` + ncnn tag `20260526`, both cached) and uploads `addons/godot_native_rl/bin/`; a `test`
  matrix runs the full `test/run_tests.sh` under Godot **4.5 + 4.6** (`.venv`/`.venv-train` cached).
  The SF smoke auto-skips (no `.venv-sf` in CI). The **Build GDExtension** step is skipped on a
  content-addressed `bin/` cache hit (key = `hashFiles('src/**','SConstruct')` + `GODOT_CPP_BRANCH` +
  `NCNN_TAG` + `runner.os` + `CACHE_VERSION`), so Python/GDScript/docs-only PRs reuse the prior binary
  and the `build` job drops to ~1–2 min; the `test` matrix always runs. On a `bin/` miss the
  extension build passes `build_library=no`, linking the **prebuilt** godot-cpp libs from the
  godot-cpp cache instead of recompiling the bindings (#85) — C++-change builds are ~2–3 min, not
  ~15. Bump `CACHE_VERSION` in the
  workflow to force a cold rebuild (also busts this `bin/` cache); bump the Godot patch versions in the
  `test` matrix to track new releases. A docs-only push/PR (only `**.md` / `docs/**`) skips the build+test jobs (`paths-ignore`, #261); merge such PRs with `scripts/dev/pr_merge_when_green.sh <PR> --no-ci-wait` since no checks run.
- **Train (chase, curriculum):** `SCENE=res://examples/chase_the_target/chase_the_target_train_curriculum.tscn
  ./scripts/train_chase.sh` — 3-stage difficulty curriculum (#28): `CurriculumController` promotes
  stages **game-side** when rolling mean episode reward clears the threshold (works with every
  backend, zero protocol change; stages in `examples/chase_the_target/chase_curriculum.json`,
  promotions print + surface via the per-agent `info` field as `curriculum_stage`). Custom trainer
  loops can override with the additive `{"type":"curriculum","stage":N}` wire message
  (`scripts/curriculum_client.py` encoders). Library: `addons/godot_native_rl/training/curriculum.gd`
  (pure logic) + `curriculum_controller.gd` (apply-at-episode-boundary node). `CurriculumController`
  also honors a launch-time `curriculum_stages=res://…json` cmdline arg that supersedes the exported
  `stages_json_path` (no .tscn edit) — used by the CI promotion smoke below (#198).
- **Train (chase):** `TIMESTEPS=120000 ./scripts/train_chase.sh` (starts SB3 trainer, launches headless
  Godot training scene which connects on port 11008). ~34 min at 120k steps. `SAVE_MODEL_PATH`/
  `ONNX_EXPORT_PATH`/`CHECKPOINT_DIR` redirect the trainer's outputs (default `models/…`) and
  `GODOT_EXTRA_ARGS` forwards extra Godot args (e.g. `curriculum_stages=…`); the `run_tests.sh`
  curriculum trainer-driven promotion smoke (#198) uses these to run a real trainer against the
  curriculum scene with a guaranteed-promote fixture and assert a promotion fires — catching
  trainer↔scene regressions (like the #186 `SCENE=` bug) no unit/wire test covered.
  **`FORMAT=torchscript` (or `both`) emits an ONNX-free `.pt` + `.pt.shape.json` instead of/alongside
  ONNX** (#52): `--format {onnx,torchscript,both}` (default `onnx`, hot path unchanged) on
  `train_chase.py`/`train_rover.py`/`train_hide_seek.py`/`export_checkpoint.py` via the shared
  `scripts/export_formats.py` dispatch (torchscript path reuses `export_torchscript.export_policy_as_torchscript`);
  the `.pt` flows into `export_to_ncnn.py` with no `--inputshape` (the sidecar auto-derives it). The
  three orchestrators forward it as `FORMAT=`.
- **Train (rover, resumable):** `./scripts/train_rover.sh` — checkpoints to `models/rover_checkpoints/`
  every 25k steps and **auto-resumes** on re-run. `FRESH=1` restart; `CHECKPOINT_FREQ=N` tune;
  `TIMESTEPS=N` raise the target to **refine** an existing model further; `BEST_CHECKPOINT=1`
  additionally saves `rover_ckpt_best.zip` whenever the rolling mean episode reward improves
  (#138 — reward-gated via `scripts/reward_checkpoint.py`, best persisted across resumes in the
  run manifest; the deploy-policy exporters prefer it, and since #146 the trainers' **inline
  end-of-run export ships the blessed best too** — `chase`/`fly_by`/`ball_chase` load+export it via
  `checkpoints.deploy_export_checkpoint` instead of the final in-memory model; **all four SB3
  trainers** — chase, rover, ball_chase, fly_by — accept `BEST_CHECKPOINT=1`). On macOS/Apple Silicon wrap
  it: `caffeinate -is ./scripts/train_rover.sh` (see sleep gotcha below).
- **Train (rover, parallel — fast):** `SCENE=res://examples/rover_3d/rover_3d_train_parallel.tscn
  ./scripts/train_rover.sh` — tiles 8 rover worlds in one process (`ParallelArena`), so godot-rl
  vectorizes over 8 agents (~Nx samples/sec). Trainer code is unchanged.
- **Train (hide & seek self-play):** `./scripts/train_hide_seek.sh` (one shared PPO policy over a
  seeker+hider AGENT group; `SCENE=res://examples/hide_and_seek/hide_and_seek_train_parallel.tscn`
  for 8 tiled worlds via `ParallelArena2D`).
- **Train (league self-play, opponent pool + ELO):** `./scripts/train_selfplay.sh` — alternating
  phases (#29): each phase trains ONE side with stock single-policy SB3 while the other plays as a
  frozen **native-ncnn ghost** (`NCNN_INFERENCE` agent — invisible to the trainer since `n_agents`
  counts only TRAINING agents) whose snapshot the in-scene `SelfPlayManager` swaps per episode from
  the opponent pool with ELO tracking (`pool.json` ledger; matchmaking defaults to
  **ELO-proximity** — near-rated sparring via a gaussian kernel on rating distance, #190;
  `pick_mode` = `elo_proximity`|`uniform`|`latest`). Phase exports land in
  `models/selfplay_pool/{seeker,hider}` (gitignored) via `selfplay_phase.py register-snapshot`.
  `PHASES`/`TIMESTEPS_PER_PHASE`/`SPEEDUP`/`ACTION_REPEAT` overrides. Library:
  `training/{elo,opponent_pool,self_play_manager}.gd` + `reload_model()` on both controllers.
- **Train (hide & seek, two distinct policies):** `./scripts/train_hide_seek_multipolicy.sh` — custom
  single-file multi-policy PPO; seeker + hider learn separate networks.
  **Simultaneous self-play (#189):** `SNAPSHOT_EVERY=<env-steps> [POOL_DIR=models/selfplay_pool]`
  cross-freezes BOTH live learners into the opponent pool mid-run (TorchScript→ncnn snapshot +
  `pool.json` ELO-ledger registration per policy — the exact #29 league layout, so
  `SelfPlayManager`/`pick_opponent` consume it unchanged): the pool grows DURING one run, no
  alternating-phase restarts. Default 0 = off (existing behavior untouched). Reruns against a
  persistent `POOL_DIR` are safe (#371): the freezer uniquifies a snapshot name that already exists
  (`seeker_live_u000002` → `_2`) instead of overwriting a prior run's weights + crashing on the
  duplicate registration, and `pool.json` writes are atomic (temp+rename, both the Python freezer
  and `SelfPlayManager._save_ledger`) so a league run reading the pool mid-write never sees torn
  JSON. Distinct policy identity is
  scene-driven (#73): each agent bakes a `policy_group` (`seeker`/`hider`) in `hide_seek_world.tscn`,
  honored only when the training scene's Sync sets `multi_policy=true` (the *same* world scene stays
  reusable by the shared-policy example, where the flag is off) — no `--multi-policy` cmdline gate.
  Each actor exported to ncnn via `export_to_ncnn.py --via torchscript`. `SCENE=`/`TIMESTEPS=`
  overrides; the trained example for the `agent_policy_names` wire field. Deploy/regress in
  `hide_and_seek_multipolicy_eval.tscn`.
- **Train (multi-policy, PettingZoo interop):** `./scripts/train_pettingzoo.sh` — multi-policy PPO over
  our own `GodotParallelEnv` PettingZoo `ParallelEnv` adapter (`scripts/godot_pettingzoo_env.py`; the
  godot_rl `GDRLPettingZooEnv` functionality without depending on the upstream class). Reads
  `agent_policy_names`, one learner per policy, each actor → TorchScript → `export_to_ncnn.py`. Interop
  proven deterministically via PettingZoo's `parallel_api_test`; live-trained fixtures committed
  (`models/pettingzoo_{seeker,hider}.ncnn.*`) with golden-inference + LOS behavioral regression
  (#118). `SCENE`/`TIMESTEPS`/`NUM_STEPS`
  overrides; exits loud if `TIMESTEPS` < one rollout batch (`NUM_STEPS` × n_agents) instead of
  silently exporting an untrained policy (#119) — lower `NUM_STEPS` for short smoke runs.
- **Train (cooperative MA-POCA):** `./scripts/train_coop_mapoca.sh` — single-file MA-POCA over
  coop_collect (#30 M2): a shared decentralized actor (parameter sharing, the only net exported to
  ncnn) + a **centralized attention critic** over the whole team's observations + a per-agent
  **leave-one-out counterfactual baseline**. `SCENE=res://examples/coop_collect/coop_collect_train_parallel.tscn`
  tiles 8 worlds (16 agents = 8 teams); the trainer groups flat agent slots into teams of
  `--team-size` and asserts world-major grouping at runtime (teammates share the identical reward, so
  a mismatch fails loud). `TIMESTEPS`/`TEAM_SIZE`/`SPEEDUP`/`ACTION_REPEAT`/`OUT`/`SCENE` overrides.
  Pure credit/masking helpers in `scripts/coop_mapoca.py` (unit-tested); actor → TorchScript →
  `export_to_ncnn.py --atol 0.05`. Posthumous-credit masking (M3) helpers present + tested.
- **Train (3DBall, PPO continuous):** `./scripts/train_ball_balance.sh` — Unity-parity tilting-platform
  ball balance (#47): 2 continuous tilt actions, 8-dim obs, `ParallelArena` 8 worlds, 500k steps
  (~30 min), TorchScript → `export_to_ncnn.py models/ball_balance.pt --atol 0.05`.
- **Train (GridWorld, PPO discrete):** `./scripts/train_gridworld.sh` — Unity-parity grid navigation
  (#48) and the `GridSensor2D` worked example: 5 discrete actions, 52-dim obs (5×5×2-layer sensor +
  goal vector), `ParallelArena2D` 8 worlds, 300k steps, ONNX → `export_to_ncnn.py`. **`MASKABLE=1
  ./scripts/train_gridworld.sh`** (#385) trains the sb3-contrib **MaskablePPO** masked variant over
  `MaskableStableBaselinesGodotEnv` (opt-in dep — the same sb3-contrib as RecurrentPPO); it exports
  the raw-logits head, and the discrete action mask is re-applied game-side at deploy (`ActionDecode`,
  `-6e4` sentinel) so train and deploy agree. Guarded-smoked in `run_tests.sh`.
- **Train (goal-conditioned reach, PPO discrete):** `./scripts/train_go_to_goal.sh` — stock SB3 PPO
  over the GoToGoal env (#386): 3 targets, exactly one signaled per episode via a `GoalSensor` one-hot,
  ONE net reaches whichever is signaled. 12-dim obs (9 `RelativePositionSensor2D` + 3 goal one-hot),
  5 discrete actions; the goal is just obs, so no new trainer. Writes `models/go_to_goal.{zip,onnx}`;
  convert with `scripts/export_to_ncnn.py models/go_to_goal.onnx --outdir examples/go_to_goal/models`
  (the shipped net is `examples/go_to_goal/models/go_to_goal.ncnn.*`). The **goal-blind ablation** proves
  the signal is load-bearing: 40–53 goals per uninterrupted 5400-frame round with the
  signal, 0–7 for the SAME net with its goal channel zeroed (five seeds). Default 1.5M steps (~17 min).
- **Train (visual chase, CNN PPO):** `./scripts/train_visual_chase.sh` — SB3 CNN PPO (MultiInputPolicy
  → NatureCNN) over pixels-only obs: the `camera_2d` key maps to a uint8 Box(36,36,3) (godot_rl routes
  "*2d" keys to uint8), frames code-rasterized game-side so training is fully headless. `RESUME=1`
  continues from `models/visual_chase.zip`; `TIMESTEPS`/`SCENE` overrides. Export is TorchScript
  (godot_rl's ONNX exporter breaks on MultiInputPolicy under torch 2.x dynamo):
  `export_to_ncnn.py models/visual_chase.pt --outdir examples/visual_chase/models --atol 0.2`
  (sidecar carries the conv inputshape; atol 0.2 = ncnn-fp16 conv headroom, argmax parity exact).
- **Train (sorter, attention encoder — CleanRL PPO):** `./scripts/train_sorter.sh` — variable-length
  entity-obs PPO (#46/#258 M2): the shared trunk is `scripts/attention_encoder.py` (masked
  multi-head self-attention over the `EntitySensor2D` `[6*4 entities][6 flags]` block → masked
  mean-pool), which reshapes the flat obs internally so the CleanRL loop is unchanged. Defaults to
  the 8-world `sorter_train_parallel.tscn`. **Export is the DIRECT hand-written `attention_policy_layers`
  writer, NOT ONNX/pnnx** — the spike (`scripts/spike_attention_ncnn.py`) recorded `pnnx-decomposed`
  (pnnx can't fuse a hand-built MHA), and the direct path is byte-pinned to the #307 ncnn-verified
  fixtures (torch↔ncnn parity ~7e-5, argmax exact). `TIMESTEPS`/`NUM_STEPS` (lower `NUM_STEPS` for a
  fast smoke so a small `TIMESTEPS` still yields ≥1 update under 8 envs)/`SPEEDUP`/`ACTION_REPEAT`/
  `OUTDIR`/`STEM`/`SCENE` overrides. The torch encoder is numerically identical to the ncnn replica
  (`make_synthetic_attention.py::encoder_forward`) — the fp16-safe `-6e4` mask and per-head `1/√d`
  scale are load-bearing (train/deploy diverge otherwise).
- **Train (sorter, SB3 attention — PPO):** `./scripts/train_sorter_sb3.sh` — the #259 M3 SB3 parity
  path: stock SB3 PPO over `StableBaselinesGodotEnv` with `policy_kwargs` =
  `AttentionFeaturesExtractor` (wraps the SAME `attention_encoder.py`) + **`net_arch=[]`** (so
  `action_net` is a single linear head → the deploy actor is `encoder → head`, the identical M2
  export contract). Exports via the same direct `attention_policy_layers` writer (pulls
  `policy.features_extractor.encoder` + `policy.action_net`), producing a same-shape ncnn graph as
  the CleanRL trainer. No VecNormalize (raw obs = training input). `TIMESTEPS`/`NUM_STEPS`/`SPEEDUP`/
  `ACTION_REPEAT`/`OUTDIR`/`STEM`/`SCENE` overrides. A deterministic SB3→ncnn export-parity unit test
  (`test/python/test_sb3_attention_export_parity.py`, no Godot) is the CI gate.
- **Train (BallChase, SAC):** `./scripts/train_ball_chase.sh` — SB3 SAC (continuous-control) over the
  BallChase env (port 11008). `SCENE=res://examples/ball_chase/ball_chase_train_parallel.tscn` tiles
  8 worlds (`ParallelArena2D`, measured 3.39× samples/sec); the trainer uses `gradient_steps=-1` so
  the SAC update-to-data ratio stays 1 under tiling (#82). Exports the deterministic actor
  (tanh(mean)) as **TorchScript** (godot_rl's
  SAC ONNX export breaks under torch 2.x dynamo), then `scripts/export_to_ncnn.py models/ball_chase_sac.pt
  --via torchscript`. Re-export a saved SAC checkpoint without retraining via
  `scripts/export_sac_torchscript.py --checkpoint models/ball_chase_sac.zip` (see issue #81 / `docs/ncnn_vs_onnx.md`).
- **Train (FlyBy, PPO continuous):** `./scripts/train_fly_by.sh` — SB3 PPO over the FlyBy plane env
  (port 11008), 2 continuous actions (`pitch`/`turn`), 8-dim plane-local obs. Exports the deterministic
  actor (action mean) as **TorchScript** → `export_to_ncnn.py models/fly_by_policy.pt`,
  plus the std sidecar via `scripts/export_action_dist.py`. (The original numpy<2/onnx-1.19 blocker
  that forced TorchScript here is gone since #126 moved `.venv-train` to numpy≥2 + onnx 1.21, but
  TorchScript still works fine, so the script is unchanged.) The play scene (`fly_by.tscn`) ships
  `deterministic_inference=true`; flip it to `false` to demo continuous DiagGaussian sampling (#64).
  `TIMESTEPS`/`SCENE` overrides.
- **Train (quadruped walk, PPO continuous):** `./scripts/train_quadruped.sh` — SB3 PPO over the
  code-built articulated quadruped (8 hinge-joint motor targets = one continuous `motors` action,
  ~29-dim obs: joint angles/vels + torso up + body-local velocity + dir-to-finish + foot contacts).
  Defaults to the tiled `quadruped_walk_train_parallel.tscn` (8 worlds via `ParallelArena`); **Jolt**
  backend (set in `project.godot`). Exports the deterministic actor as **TorchScript** →
  `export_to_ncnn.py models/quadruped_walk.pt --atol 0.05` (strong policies emit larger logits — the
  default 0.01 atol is marginally too tight). The reward is **forward-velocity-driven with a lateral
  penalty** (the v1 survival-only reward found a balance-in-place optimum ~3m; v2 forward-only lunged,
  fell early and drifted sideways/backward in some Jolt realizations ~2–10m; v3 forward + |lateral|
  penalty + rebalanced upright/alive/fall walks ~21m straight at ~1.1 m/s). `CHECKPOINT_FREQ=N` saves
  SB3 `.zip` snapshots every N env-steps (learning-stage demos → `models/stages/`).
  `TIMESTEPS`/`SPEEDUP`/`ACTION_REPEAT`/`SCENE` overrides; wrap in `caffeinate -is` on macOS. The
  committed 6M-step net ships in `examples/quadruped_walk/models/`, deploy-watched via
  `quadruped_walk_track.tscn`. **M2 (hurdles):** `OUT=models/quadruped_hurdles
  SCENE=res://examples/quadruped_walk/quadruped_hurdles_train_parallel.tscn ./scripts/train_quadruped.sh`
  — same trainer, hurdles world (35-dim obs incl. 6 hurdle rays), 3-stage curriculum promotes
  game-side; `OUT=` redirects the save/export stem, `CKPT_DIR=` the snapshot dir.
  **Solid-hurdle JUMP (#286):** `OUT=models/quadruped_jump
  SCENE=res://examples/quadruped_walk/quadruped_jump_train_parallel.tscn
  INIT_FROM=models/quadruped_hurdles.zip ENT_COEF=0.01 ./scripts/train_quadruped.sh` — the #60 M2
  hurdles were **perception-only** (StaticBody layer 2, `mask=0` — the creature trotted THROUGH
  them); #286 makes them **physically solid** (`HurdleTrack.solid=true` → collision layer 3: bit 1
  the creature collides + bit 2 the sensor still reads) so the quadruped must actually **leap** them.
  Adds jump-launch reward shaping (`jump_weight`, pure `JumpMath.approach_jump_reward` rewards upward
  torso velocity while a hurdle is close ahead — both **gated off by default so the shipped
  perception net is byte-identical**) + a low→tall solid curriculum promoting on `success_rate`.
  Warm-started from the hurdles runner (same 35-dim obs). The **shipped net is v2** (3M steps,
  warm-started from the v1 jump net, `jump_vy_cap` lowered 3.0→1.5 for a controlled hop instead of a
  wild over-launch, + a chain→tall→taller→max curriculum ramping to **0.50 m** — the curriculum races
  to the max stage by ~1.2M steps): it reliably **leaps the first solid wall at ANY height 0.3–0.5 m**
  (clears a **solid 0.50 m wall** — the top of the target range — and reaches ~15.7 m at 0.30 m), with
  a cleaner, lower, more level leap (~1.17 m apex at 0.40 m vs v1's 1.5 m nose-dive). Deployed in
  `quadruped_jump_track.tscn`; behavioral regression at **0.30 m** (`quadruped_jump_trained_scene.tscn`,
  reliably 15.7 m / 1 clear; regression asserts min 6 m / 1 clear — Jolt is cross-machine
  nondeterministic, CI's slower physics reaches only ~8.5 m for the same net, so the bound is loose,
  like the perception-hurdles check). Honest limit: it clears **1** tall wall reliably, **not** a full
  multi-hurdle 0.3–0.5 m course (the second wall stops it) — reliable multi-hurdle tall leaping stays
  open on #286. (v1 — the earlier wild-dive net that chained two 0.20 m walls but barely cleared 0.30 m
  — was superseded.) Deploy pins `action_repeat=4`. Screenshot capture: `quadruped_jump_capture.tscn`
  under `xvfb`. Training gotcha: a cold torch import + `--init_from` load can exceed `train_quadruped.sh`'s
  startup `sleep` → Godot falls to HUMAN mode and the trainer's `accept()` times out; bump `STARTUP_DELAY`
  or launch Godot only after the trainer logs "waiting for remote GODOT connection".
- **Train IN-ENGINE (ES — no Python, no socket, no backprop):** `godot --headless --path .
  res://examples/chase_the_target/chase_es_train.tscn` — the native ES trainer (#131): `ESTrainer`
  node (drop-in for `NcnnSync`; same agent contract, `action_repeat`/`speed_up`) evolves a flat θ
  via OpenAI-ES (`training/es_math.gd`, pure) or **sep-CMA-ES** (`optimizer="cma_es"` / cmdline
  `optimizer=`; `training/cma_math.gd` — diagonal-covariance CMA-ES with self-adapting step size +
  per-coordinate variances, O(θ) per generation), turns each candidate into a live ncnn net in memory
  (`training/ncnn_weights.gd` θ⇄buffers codec — bijective, so `warm_start_*_path` fine-tunes a
  shipped net on-device; since #328 this includes **pnnx-exported PPO nets** — a structural
  adapter parses foreign MLP params (incl. fused `9=` activations, #340) + fp16-tagged bins,
  CI-proven by adopting the chase PPO net bit-for-bit at gen-1 fitness ~5; plain MLPs only —
  CNN policies refuse loud), fitness = episodic return from the existing reward system. Checkpoints
  ARE deploy artifacts (`.ncnn.{param,bin}` in `out_dir`); multi-agent scenes evaluate candidates
  in parallel waves; fitness comparability is built in (common-random-numbers `seed_games` via the
  agent's `game_path`, k-episode averaging `episodes_per_candidate`, trainer-owned horizon
  `episode_decisions` — agents' `reset_after` is overridden so a self-reset can't zero the tail
  reward before the trainer reads it). Proven live: `chase_es_train_parallel.tscn` (8 tiled worlds
  via `ParallelArena2D`) took mean fitness −0.9 → **13.5** in 400 generations (~25 min); the best
  net ships as `examples/chase_the_target/models/chase_es.ncnn.*` with a behavioral regression
  (`trained_es_chase_scene.tscn`, 19 catches/1800 frames through the standard inference
  controller). Measured on chase (200-gen paired run, same seeds): sep-CMA-ES best mean **13.4**
  vs OpenAI-ES **2.3** — CMA passed the baseline's whole-run best by gen 22 and matched the
  historical 400-gen result in ~140 gens; prefer `cma_es` for new from-scratch runs (the parallel
  chase scene keeps `openai_es` so the committed net stays reproducible). The launcher's
  **Evolution Lab** demo (`evolution_lab.tscn`, #291) shows it live:
  8 worlds train on screen (with `optimizer="cma_es"`) while a champion world hot-swaps onto every blessed checkpoint
  (`checkpoint_saved` signal → `reload_model`); HUD learning curve, keys 1/2/3 = speed. Small
  nets + dense rewards only (ES is sample-inefficient). **Warm-start fine-tuning** (PR #298):
  `chase_es_finetune_parallel.tscn` warm-starts from the shipped net against a FLEEING target
  (`chase_drift_game.gd`, flee 260 px/s) — measured value is **time-to-competence** (warm gen-1
  mean 3.9 vs cold-start 0.67 after 300 generations, replicated at two settings); adapted net +
  pipeline regression in `trained_es_drift_scene.tscn`. Honest limit, documented in the spec:
  same-arch fine-tuning has ~no headroom when the obs lack the features the shift demands (no
  target velocity → informed pursuit is already the representable optimum). Seeded chase evals:
  the checker re-rolls the first layout post-seed or the run is nondeterministic (game._ready
  rolls it from the unseeded RNG). **On unseedable-physics envs (#328 pt 2, closed):**
  `quadruped_es_finetune{,_parallel}.tscn` warm-start the shipped PPO walker (adopted bit-for-bit
  via the pnnx adapter) but Jolt has no CRN — measured limit: adequately budgeted (λ=32/k=3, 8
  tiled worlds) ES **preserves** the physics warm-start (234–330 band, never collapses) but
  **can't climb** it; an under-sized run (λ=8/k=2) collapsed 336→35, a budget artifact, not the
  physics. Set `seed_games=false` (no `seed_rng` to hit) and `bless_margin>0` (the blessing test
  compares noisy means, so a drifted gen can else displace the warm-start, #354). Improve physics
  policies with the Python gradient backends; ES climbs only on kinematic/seedable envs.
  **Gotcha found here:** ncnn's from-memory load ALIASES the source buffer (`DataReaderFromMemory`
  zero-copy) — the runner reads from a private owned copy that outlives the net; never assume a
  from-memory load copied the weights. (And never SUBCLASS ncnn classes in the extension — iOS
  links ncnn without RTTI, so the base `typeinfo` is undefined.)
- **Train (chase, CleanRL backend):** `./scripts/train_cleanrl.sh` — single-file CleanRL-style PPO over
  godot_rl's `CleanRLGodotEnv` (same chase scene + port 11008; `TIMESTEPS`/`SPEEDUP`/`ACTION_REPEAT`
  overrides). Exports ONNX (`models/chase_cleanrl_policy.onnx`) consumable unchanged by `export_to_ncnn.py`.
  **Intrinsic reward (#27/#201):** `INTRINSIC=rnd|icm [INTRINSIC_COEF=0.5] ./scripts/train_cleanrl.sh`
  adds a curiosity bonus to the env reward for sparse-reward exploration (training-only — deploy
  unchanged; pluggable `scripts/intrinsic.py`). `rnd` = Random Network Distillation (state-only, #27);
  `icm` = Intrinsic Curiosity Module (#201) — a learned feature encoder + inverse model (predicts the
  action, shaping the encoder toward controllable features) + forward model (predicts next features;
  its error is the bonus, so it needs the action + next obs). Pure helpers + torch-guarded RND/ICM
  tests + guarded CleanRL+RND and CleanRL+ICM CI smokes.
  **GAIL imitation (#61):** `IMITATION=gail DEMOS=examples/chase_the_target/demos/chase_expert_demos.json
  ./scripts/train_cleanrl.sh` REPLACES the env reward with a GAIL discriminator reward (`scripts/gail.py`):
  D(obs, action)→P(expert), reward = softplus(D), D trained adversarially (expert pairs→1, policy→0)
  on the recorded demos (#10). The policy learns to imitate with **zero env reward**. Pure helpers +
  torch-guarded discriminator tests + guarded CleanRL+GAIL CI smoke. Discrete single-head (chase);
  pure GAIL on a small demo set is sample-inefficient (learns to chase but not robustly in ~300k steps
  — lower the discriminator LR + train longer for a deploy net). AMP (reference-motion priors) is the
  deferred half — needs motion-clip data this repo doesn't have.
- **Train (chase, SampleFactory backend):** `./scripts/train_sf.sh` — SampleFactory async PPO over
  godot_rl's bridge (same chase scene; serial/sync + `normalize_input=False` so the actor is a plain
  MLP). Runs in the isolated **`.venv-sf`** (SF pins `gymnasium<1.0`); exports the SF checkpoint to
  **TorchScript** via `export_sf_to_torchscript.py` → ncnn (`.venv-sf` can't onnx-export).
  `TIMESTEPS`/`SPEEDUP`/`ACTION_REPEAT`/`BASE_PORT`/`EXPERIMENT`/`TRAIN_DIR`/`OUTDIR` overrides.
- **Train (chase, RLlib backend):** `./scripts/train_rllib.sh` — stock Ray/RLlib PPO (new API
  stack) over the godot_rl wire protocol via a thin custom gymnasium adapter (the stock
  `RayVectorGodotEnv` is old-API-stack only). Shares **`.venv-train`** (ray add-on installed on top;
  `gymnasium==1.2.2`, godot-rl `--no-deps` — #126); single socket (`num_env_runners=0`);
  exports the RLModule actor → TorchScript → `export_to_ncnn.py`. Ecosystem interop (#110), not a
  replacement for the custom trainers. `TIMESTEPS`/`SPEEDUP`/`ACTION_REPEAT`/`BASE_PORT`/
  `EXPERIMENT`/`TRAIN_DIR`/`OUTDIR`/`SCENE` overrides.
- **Train (multi-policy RLlib via PettingZoo):** `./scripts/train_rllib_pettingzoo.sh` — stock
  RLlib **multi-agent** PPO over `ParallelPettingZooEnv(GodotParallelEnv)` (#123): one policy
  module per `agent_policy_names` entry (hide & seek seeker+hider), spaces squeezed per agent
  (`Dict['obs']`→Box, `Tuple(Discrete)`→Discrete), each RLModule actor → TorchScript
  (`export_rllib_to_torchscript.py --module_id <name>`) → ncnn. The squeezed env renames the
  adapter's integer agents to `<policy>_<index>` (from the wire's `agent_policy_names`), so the
  `policy_mapping_fn` (`policy_of`) is a pure `<policy>_<index>`→`<policy>` string parse —
  stateless, which sidesteps the ray-cloudpickles-`__main__`-by-value trap that breaks a
  module-global registry (gotcha, see docs/dev/gotchas.md). `env_meta.json` (obs_dim/nvec/policies)
  is still written at construction for the per-policy export step. Same overrides as the RLlib
  backend; guarded smoke.
- **Train (chase, SKRL backend):** `./scripts/train_skrl.sh` — stock **skrl 2.1** PPO (torch) over
  the shared single-agent gymnasium adapter (#25, backlog 19); models are user-authored skrl
  mixin classes over plain `nn.Sequential` trunks, so the deploy trunk (obs→logits) is traced to
  TorchScript **inline** (no checkpoint introspection) → `export_to_ncnn.py`. Optional
  `requirements-skrl.txt` add-on for `.venv-train` (ray-add-on pattern); guarded smoke. skrl 2.1
  gotchas: `PPO_CFG` dataclass (v1's dict is gone) and `Model.compute` is called **positionally**
  — define `compute(self, inputs, role="")`. `TIMESTEPS`/`ROLLOUTS`/`BASE_PORT`/`OUTDIR`/`SCENE`
  overrides.
- **Train (memory chase, RecurrentPPO/LSTM):** `./scripts/train_chase_memory.sh` (#378 — closes
  item 22's deferred half) — sb3-contrib **RecurrentPPO** over the partially-observable **memory
  chase**: the target's obs slots BLINK out (visible 2 decisions / hidden 6 + a visible flag;
  agent pos always observed — `chase_memory_obs.gd`), so the LSTM must REMEMBER the target and
  integrate its own motion while blind. 8-world `chase_memory_train_parallel.tscn` (pins
  `read_timeout_sec=300` — a slow RecurrentPPO update phase under CPU contention outlived the
  60s default and killed a run; + 50k-step checkpoints via `CHECKPOINT_FREQ`/`CKPT_DIR`). Export
  = `scripts/export_recurrent_ppo.py`: the actor (lstm_actor→policy_net→action_net) wrapped as
  `(obs,h,c)→(out,h',c')`, legacy ONNX→pnnx→ncnn — pnnx keeps the LSTM state blobs as
  `in1/in2→out1/out2`, the EXACT item-22 `recurrent.json` contract, so deploy needed zero
  changes; single-layer LSTM only (fails loud); verifies **carried-sequence** torch↔ncnn parity
  (single-step can't see a broken state loop). Opt-in add-on `requirements-recurrent.txt`
  (tiny; CI installs it → the guarded smoke runs there). The shipped 400k net catches **7–11
  /1800 frames**; the **memory-is-load-bearing regression** runs the SAME net with
  `ablate_memory=true` (state zeroed before every decision) and it catches **0** —
  `chase_memory_{trained,ablated}_scene.tscn`. Deploy demo `chase_memory.tscn` (blinking
  target; faint ring = hidden from the policy), in the launcher. `TIMESTEPS`/`N_STEPS`/
  `SPEEDUP`/`ACTION_REPEAT`/`SAVE_MODEL_PATH`/`OUTDIR`/`SCENE` overrides. **Gotcha
  (gotchas.md): `ncnn.Mat(numpy)` ALIASES the buffer + python extraction is lazy — keep every
  input array referenced past `extract()`, or state blobs silently read reused memory** (a
  convincing converter-bug decoy: single-step parity exact, carried-state "failing" ~0.3; the
  C++ extension was never wrong).
- **Train (chase, NumPy twin — NO Godot, NO socket):** `./scripts/train_chase_twin.sh` (#37) — SB3 PPO
  over `scripts/chase_twin_env.py`, a pure-NumPy Gymnasium **twin** of the chase env that reproduces
  the Godot dynamics EXACTLY (obs byte-identical to `ChaseObs`; `action_repeat=8` sub-frames at Δt=1/60
  → 40 px/step = `touch_radius`; unit-tested vs the GDScript formulas). Trains over many in-process
  copies (`SubprocVecEnv`) with no engine/socket in the loop, then exports the actor → TorchScript →
  ncnn; because the dynamics match, the net drops straight into the chase deploy scenes. The
  **sim-to-deploy gap** is validated in the real engine by `trained_chase_twin_scene.tscn` (standard
  chase behavioral checker, catches ≥ 5). NumPy not JAX — the win is deleting the socket+engine (a JAX
  batch backend is a noted extension, #361). `TIMESTEPS`/`N_ENVS`/`OUT`/`OUTDIR` overrides.
  **Raycast twin (#364):** `./scripts/train_chase_rays_twin.sh` — the same approach with the missing
  RAY axis proven: `chase_rays` = chase + 4 solid AABB obstacles (CODE-side minimal-penetration
  blocking, twin-exact — not engine physics) + an 8-ray surround `RaycastSensor2D` (cone 315°,
  length 300; obs 5+8=13). The twin's slab-method **analytic ray-vs-AABB matches the engine's real
  physics raycasts EXACTLY** (worst |err| 0.0 on the committed golden fixture
  `test/fixtures/chase_rays_golden_obs.json`, pinned from BOTH sides — `test_chase_rays.gd` real
  physics vs `test_chase_rays_twin_env.py` analytic), so the NumPy-trained net (2M steps,
  ~2000 steps/s, ~17 min; actions sampled at deploy, #391) deploys against real casts and catches 15+/1800 frames
  (`trained_chase_rays_scene.tscn`; play scene `chase_rays.tscn`, in the launcher). Honest limit:
  only analytic shapes (AABB/circle) twin exactly — Jolt physics envs have no analytic form (#60).
  **JAX batch twin (#361):** `./scripts/train_chase_jax.sh` — the twin's step/obs/reward ported to
  JAX (`scripts/chase_twin_jax.py`, `batched_step` = one jit kernel over the whole env batch;
  numerical parity with the NumPy twin unit-tested) + a PureJaxRL-style single-file PPO
  (`train_chase_jax.py`: scan rollouts, GAE, minibatch updates — all jit). Measured **~104k
  env-steps/s on CPU at batch 128** (1M steps in 9.6 s; ~47× the NumPy twin's ~2.2k, ~3 orders of
  magnitude past the wire bridge; same code runs unchanged on GPU). Deploy: flax params →
  weight-copied torch MLP (unit-tested parity seam `params_to_torch_actor`) → TorchScript →
  `export_to_ncnn.py`; the committed net catches 18/1800 frames in the real engine
  (`trained_chase_jax_scene.tscn` — deploy needs NO jax). Opt-in dep: `.venv-train/bin/pip install
  -r requirements-jax.txt` (jax/flax/optax; guarded trainer smoke, like tune/hub).
- **Tune hyperparameters (Optuna):** `./scripts/tune_optuna.sh` — an Optuna PPO HP search over an
  example via the godot-rl bridge (#113, godot_rl parity). Each trial samples a PPO HP set, runs a
  short training trial, and reports `ep_rew_mean` (maximized); prints + writes the best set to
  `models/best_hyperparams.json`. The tuner spawns one headless Godot client **per trial** (each on
  `base_port + trial.number`, so back-to-back trials don't collide on a TIME_WAIT socket). Isolated
  dep — install once: `.venv-train/bin/pip install -r requirements-tune.txt`. Overrides:
  `N_TRIALS`/`TRIAL_TIMESTEPS`/`SCENE` (a `*_train_parallel.tscn` is faster where it exists)`/SPEEDUP`/
  `ACTION_REPEAT`/`BASE_PORT`/`STORAGE` (e.g. `sqlite:///optuna.db` to persist/resume)`/STUDY_NAME`.
  Pure helpers (HP space, minibatch-divisibility fix, `ep_rew_mean` extraction) unit-tested in
  `test/python/test_tune_optuna.py`.
- **Design rewards with an LLM (Eureka-style, #62):** `.venv-train/bin/python scripts/design_reward_llm.py
  --provider anthropic|openrouter|ollama --model <m>` — an outer search where an LLM proposes
  declarative reward **recipes** (JSON over the shipped `RewardBuilder` vocabulary; NO code
  execution) and each candidate is scored by a **fixed task metric** (Eureka's key idea — never
  optimize the reward you search over). Same outer-loop shape as the Optuna tuner (one headless
  training run per candidate on `base_port + i`), sampler swapped Optuna→LLM. Recipes are
  interpreted game-side by `addons/godot_native_rl/reward/reward_recipe.gd`, validated against the
  game's `get_reward_affordances()` manifest so an LLM can't reference a hook that doesn't exist;
  `ChaseAgent` builds from a recipe when `reward_recipe_path`/`reward_recipe=` is set (empty =
  shipped reward). Pure core `scripts/reward_design.py` (recipe validation, the three provider
  adapters behind one HTTP-seam interface, prompt/reflection, evolution, fitness) is stdlib +
  unit-tested with no network/venv (`test/python/test_reward_design.py`); the game-side dogfood
  (`test/unit/test_reward_recipe.gd`) proves the committed chase recipe reproduces `ChaseAgent`'s
  reward exactly. v1 = chase only; the live loop needs `.venv-train` + an API key (or local Ollama).
- **Throughput check:** `./scripts/throughput_compare.sh` — short fresh runs of the parallel vs
  single-agent scene into temp dirs (never touches `models/`); prints samples/sec + speedup **plus a
  per-step phase breakdown** (`collect_obs` / `serialize_send` / `await_action`) so you can see whether
  the sim, JSON serialization, or the socket round-trip dominates. The breakdown comes from `NcnnSync`'s
  opt-in `StepProfiler`, enabled with the `profile=true` cmdline arg (zero overhead otherwise).
- **Export a checkpoint (no full run):** `.venv-train/bin/python scripts/export_checkpoint.py`
  (latest checkpoint → `models/rover_policy.onnx`, non-destructive) then `scripts/export_to_ncnn.py`.
  Checkpoint selection is shared/`scripts/checkpoints.py`: trainers resume by **highest step
  count** (mtime-free, so `FRESH`/`cp -p`/backups can't pick a weaker ckpt); exporters deploy by
  **manifest-blessed best → `*_best.zip` → highest-step → mtime(legacy)** (#105). Each run keeps a
  `<checkpoint_dir>/manifest.json` (atomic writes): the step checkpoints it wrote + the blessed
  best (#138) with its reward; every reader tolerates a missing manifest (pre-manifest runs fall
  through to filename parsing).
- **Export a checkpoint → TorchScript (ONNX-free):** `.venv-train/bin/python scripts/export_torchscript.py
  --checkpoint <ckpt.zip>` — traces the deterministic actor to `models/policy.pt` **and writes a
  `models/policy.pt.shape.json` sidecar**, so `export_to_ncnn.py models/policy.pt` auto-derives the shape
  with no flag (no `onnxscript`/dynamo hop). Same pnnx parity check; keep the ONNX path as default/fallback.
- **Convert + verify (one command):** `.venv-train/bin/python scripts/export_to_ncnn.py models/model.onnx`
  (auto-derives inputshape, runs pnnx, verifies parity, cleans intermediates). Flags: `--skip-verify`,
  `--keep-intermediates`, `--inputshape`, `--outdir`, `--via {onnx,torchscript,auto}`. Underlying manual
  steps: `../.venv/bin/pnnx model.onnx 'inputshape=[1,5],[1]'` then `scripts/verify_ncnn_parity.py <onnx>
  <param> <bin> in0 out0`.
- **Convert TorchScript → ncnn (skip ONNX):** `.venv-train/bin/python scripts/export_to_ncnn.py
  models/policy.pt` — runs pnnx on a `.pt`/`.ptl` directly (one fewer hop, pnnx's native format).
  `--via` defaults to `auto` (routes by extension). `inputshape` is **auto-derived** for `.pt` too: from
  a `<model>.shape.json` sidecar (`{"inputshape": "[1,5]"}` or `{"shape": [1,5]}`), else best-effort
  from the first `Linear` layer (MLPs); pass `--inputshape '[1,5]'` to override (still **required** for a
  conv-first stem — spatial dims aren't recoverable from weights). Parity = `torch.jit` vs ncnn at atol=1e-2.
- **Direct module → ncnn (no ONNX/TorchScript/pnnx):** `.venv-train/bin/python
  scripts/export_statedict_to_ncnn.py --checkpoint <ckpt.zip>` — writes `.ncnn.{param,bin}` straight
  from an SB3 MLP policy by hand-mapping layers (Input/Linear/ReLU/Tanh/Sigmoid/Flatten only; fails
  loud otherwise). Zero toolchain-deprecation exposure; simple feed-forward nets only. **Validate with
  `verify_ncnn_parity.py` before deploy** (the format writer is unit-tested; the round-trip isn't yet).
- **Export VecNormalize stats (deploy):** `.venv-train/bin/python scripts/export_vecnormalize.py
  vec_normalize.pkl` → JSON; set the controller's `obs_norm_stats_path` so `ObsNormalize` replays
  the obs mean/std game-side before inference (policies trained with SB3 `VecNormalize`).
  `--stem <model-stem>` writes the stem-coupled `<stem>_vecnorm.json` instead (#363) so the stats
  ride along on a Hub push/pull.
- **Export continuous action std (deploy):** `.venv-train/bin/python scripts/export_action_dist.py
  models/policy.zip` → `*_action_dist.json`; set the controller's `action_dist_stats_path` and
  `deterministic_inference=false` so `ActionDecode` samples `mean + std·N(0,1)` (PPO DiagGaussian,
  game-side) instead of the mean. PPO continuous only (SAC std is state-dependent — out of scope).
- **Quantize to INT8 (deploy):** `./scripts/build_ncnn_tools.sh` (once) then
  `.venv-train/bin/python scripts/export_int8.py models/m.ncnn.param models/m.ncnn.bin
  --width W --height H --channels C --outdir models` (optimize → KL-calibrate → ncnn2int8 →
  argmax-parity). Produces `m_int8.ncnn.{param,bin}`; deploy via `NcnnRunner` like fp32.
- **Share/fetch models on Hugging Face Hub (#31):** `.venv-train/bin/python scripts/hf_hub.py push
  <dir|stem> <repo_id>` uploads a model dir (all models) or one stem/param path (that model + its
  `*.recurrent.json`/`*_action_dist.json`/`*_vecnorm.json` sidecars, #363 — the card gains an
  `obs_norm_stats_path` deploy hint when norm stats ship) with an auto-generated model card;
  `pull <repo_id> <dest>` fetches them back. Token: `--token` → `HF_TOKEN` → cached login. Isolated
  opt-in dep — install once: `.venv-train/bin/pip install -r requirements-hub.txt` (`huggingface_hub`
  is imported lazily, so the pure helpers stay import-free). Pure helpers + injected-client
  push/pull orchestration unit-tested (`test/python/test_hf_hub.py`); live push/pull is manual
  (needs a token + network).
- **Record + replay episodes (#39):** drop a `ReplayRecorder` node
  (`addons/godot_native_rl/training/replay_recorder.gd`) into any training scene — it taps
  `NcnnSync`'s additive `actions_received`/`step_sent` signals (zero agent changes) and writes one
  `gnrl_replay_v1` JSON per episode (ring of `keep_last`) to `out_dir`; opt-in
  `game.get_replay_state()` enables exact initial-state restore. Replay via `ReplayPlayer`
  (`chase_replay.tscn`, set `replay_path`) — feeds recorded actions at the recorded
  `action_repeat` cadence, no policy involved. Exact for kinematic seeded games (chase —
  CI-asserted by `replay_determinism_scene.tscn`); approximate under physics (Jolt
  cross-run nondeterminism, see #60). `record_all_agents=true` captures EVERY agent slot with
  independent per-agent episode segmentation/files (#195); `attach_agent(agent)` records a
  DEPLOYED inference agent with no trainer/Sync at all — actions from the `inference_step`
  signal, episodes via `n_steps` wrap, rewards as deltas against a
  recorder-side baseline re-snapshotted at each n_steps wrap (#330 — deployed agents never zero
  their accumulator; the pre-reset tail + the new episode's first window fold into the baseline
  and are not capturable; #194). Call
  `flush_inference_episodes()` before quitting a recording session.
- **Record replay → video (#40):** `scripts/record_replay_video.sh [OUT.avi] [FRAMES]` renders a
  replay to a clip via Godot's `MovieWriter` (`--write-movie`): it records one chase episode from the
  deployed net (`record_chase_replay.tscn`), then plays it in `chase_video.tscn` under
  `xvfb-run godot --write-movie` — the scene quits when the replay ends
  (`ReplayPlayer.quit_on_finish=true`), so the clip is bounded. `ReplayPlayer` also honors a cmdline
  `replay_path=` (pure `parse_replay_path_arg`, unit-tested) so one video scene renders any episode.
  Rendering needs a display (headless can't), hence xvfb; codec follows the OUT extension
  (`.avi`=MJPEG, `.png`=frame sequence). Not in headless CI by design.
- **Record expert demos:** `godot --headless --path . res://examples/chase_the_target/record_chase_demos.tscn -- --demo-out=PATH --demo-trajectories=N`
  (offline — no trainer/socket; `gnrl_v1` default format; set `demo_format="godot_rl"` on the `NcnnSync` node for stock-tooling interop).
- **Behavior cloning:** `.venv-train/bin/python scripts/train_bc.py --demos PATH --out models/bc.pt`
  then `.venv-train/bin/python scripts/export_to_ncnn.py models/bc.pt` (deploys via the normal ncnn pipeline).

## Operational gotchas

Full list (learned the hard way): **[docs/dev/gotchas.md](docs/dev/gotchas.md)**. The few that bite
daily:
- **`class_name` is unreliable headless** — prefer path-based `extends "res://addons/..."`.
- **Three venvs** — `.venv` (3.14, pnnx+torch) convert; `.venv-train` (3.13) train + verify +
  **RLlib** (SB3 2.8.0 + gymnasium 1.2.2 + numpy≥2 + ray add-on; godot-rl `--no-deps`; also runs
  `export_to_ncnn.py`); `.venv-sf` (3.13, SampleFactory — pins `gymnasium<1.0`, so still isolated)
  for the SF backend only. Create all with `./scripts/setup_training.sh`. (RLlib folded into
  `.venv-train` in #126, retiring `.venv-rllib` and the old numpy<2/onnx==1.17.0 pin hack; SF stays
  separate until SampleFactory ships a gymnasium-1.x release.)
- **macOS: never sleep during training** — wrap in `caffeinate -is`.
- **Rebuild the extension on a fresh clone** — `addons/godot_native_rl/bin/` is gitignored.

## Conventions

- **Deeper dev reference** (architecture, data flow, the long-form "why") lives in
  `docs/dev/DEVELOPMENT.md`. Keep CLAUDE.md terse (it's always-loaded); put new deep-dives there.
- GDScript uses **TAB** indentation. Dependency-free headless test harness at `test/harness.gd`
  (tests `extends SceneTree`, run via `godot --headless --path . --script res://test/...`).
- The reusable library lives under `addons/godot_native_rl/`; reference moved scripts by their
  full `res://addons/godot_native_rl/...` path and prefer **path-based `extends`** over bare
  `class_name` (see the headless gotcha above). Favor pure helpers + thin node wrappers and small,
  focused files.
- **Godot 4.6 `:=` can't infer from an untyped value** — `var xs := some_untyped_var.get_children()`
  fails to parse (`Cannot infer the type`). Annotate explicitly: `var xs: Array = ...`.
- Python: 4-space indentation; tests are stdlib `unittest` under `test/python/` (auto-discovered by
  `run_tests.sh`); keep heavy imports (torch/SB3) lazy inside `main()` so pure helpers stay testable.
- Use the **superpowers workflow**: brainstorm → spec (`docs/superpowers/specs/`) → plan
  (`docs/superpowers/plans/`) → TDD implement on a feature branch. Don't push to `main` directly.
- **Before every push, check and update the docs** so they match the change: README, this
  `CLAUDE.md`, and `docs/godot-rl-gap-analysis-2026-06-02.md`. Also flip the checkbox in
  `docs/BACKLOG.md` and close the GitHub issue (`Closes #NN`) if the change ships a listed item.
  Stale paths/commands/state count as a bug — fix them in the same change, not later.

## Roadmap & backlog

- **Strategy + gap analysis:** `docs/superpowers/specs/2026-05-30-feature-parity-roadmap-design.md`
  (four tracks: Sensors, Multi-Agent, Training Algorithms, DX/Distribution).
- **Novel addons + protocol findings:**
  `docs/superpowers/specs/2026-05-30-novel-addons-and-protocol-design.md` (10 addons in neither
  godot_rl nor Unity; 4 protocol upgrades incl. the `terminated`/`truncated` correctness fix).
- **Open work (primary SSOT):** GitHub issues — labelled `backlog` + `area:*` + `priority:1–5`.
  Say "do issue #N". New items go to GitHub only.
  `docs/BACKLOG.md` tracks the originally-listed items until they're all done (then retires);
  it's updated by each closing PR but not extended with new entries.
  - **Done:** 1 (Signal→Reward + RewardBuilder), 2 (export_to_ncnn helper), 3 (RaycastSensor2D/3D),
    4 (ncnn_vs_onnx guide), 5 (addon structure + controller refactor), 6 (3D rover + trained model +
    golden regression), 7 (RelativePositionSensor2D/3D), 42 (RelativePositionSensor multi-target + PositionSensor parity),
    8 (CameraSensor — hex image obs protocol),
    36 (deploy-side image inference — `run_inference_image` glue + synthetic-CNN golden),
    30 (ParallelArena — parallel multi-agent training, ~6.2× speedup measured),
    12 (Hide & Seek example — 2D 1v1 parameter-sharing self-play, scaffold + smoke test),
    21 (continuous + multi-key action deploy),
    24 (obs-normalization VecNormalize parity),
    13 (INT8 quantization export), 17 (CleanRL backend — single-file PPO over `CleanRLGodotEnv`),
    33 (TorchScript → ncnn direct export, `--via {onnx,torchscript,auto}`),
    11 (GridSensor2D/3D — query-based cell detection, per-layer overlap counts),
    39 (`get_obs_space()` on controllers — already present),
    40 (ISensor2D/3D interface + `collect_sensors()` sensor auto-discovery),
    41 (RaycastSensor2D/3D `class_sensor` multi-class detection — per-ray multi-hot layer slots +
    optional other/closeness, pure `raycast_math.encode_ray_class`; 2D added alongside 3D),
    44 (`INHERIT_FROM_SYNC` per-agent control mode — already present in `NcnnSync._get_agents()`),
    20 (multi-policy `policy_name` wire field — `agent_policy_names` in env_info; the rest of the
    old item-20 catalog line was split 2026-06-03 into items 46–54, trained example is item 45),
    45 (multi-policy trained example — Hide & Seek seeker+hider as two distinct policies via a custom
    single-file multi-policy PPO over `CleanRLGodotEnv`, scene-driven `policy_group` + `Sync.multi_policy`
    identity (#73, replaced the original `--multi-policy` cmdline gate),
    TorchScript→ncnn export, golden-inference + deterministic LOS behavioral regression),
    GitHub #73 (cleaner multi-policy identity — agents bake a `policy_group`; `NcnnSync.multi_policy`
    (default false) decides whether to honor it in `agent_policy_names`, so the single hide&seek world
    scene serves both the shared and the distinct-policy examples with no cmdline gate. Note: GitHub
    issue #73.),
    43 (stochastic action sampling — `deterministic_inference`/`inference_seed` on controllers,
    discrete softmax-sample via seedable RNG in core),
    22 (recurrent/LSTM deploy — `NcnnRunner.run_inference_multi` multi-IO + `NcnnControllerCore`
    hidden-state carry + `recurrent.json` sidecar; synthetic-LSTM golden; the deferred real
    RecurrentPPO train/export half closed by #378, see the memory-chase entry below),
    10 (expert-demo recording — pure `DemoRecorder` + `NcnnSync` `RECORD_EXPERT_DEMOS` mode,
    `gnrl_v1`/`godot_rl` formats, Python loader + `train_bc.py` BC trainer, chase scripted-expert
    example + committed sample + headless smoke),
    46 (ObsHistoryBuffer — frame-stacking sensor wrapper, #17; pure FrameRing + dimension-agnostic
    Node, zero-filled window, per-episode reset),
    47 (RunningNormSensor — online VecNormalize-parity normalization, #18; pure RunningStats Welford,
    freeze + JSON sidecar persistence, game-side so no Python at deploy).
    GitHub #45 (algorithm-agnostic train/deploy contract — note: GitHub issue #45, **not** internal
    item 45 which is the multi-policy trained example/#26; proven for non-PPO by synthetic DQN
    unbounded-Q argmax + SAC tanh-squash fixtures through the real ncnn pipeline,
    `test_algorithm_agnostic_golden_inference.gd`; live-trained SB3 SAC regression filed as
    follow-up #74).
    GitHub #74 (trained SB3 SAC non-PPO regression — live train → TorchScript export → ncnn →
    behavioral check; continuous BallChase env ported from godot_rl_agents_examples; the
    live-trained follow-up to #45. Note: GitHub issue #74.)
    GitHub #81 (SAC ONNX export broken under torch 2.x — standardized on TorchScript: promoted
    `export_sac_actor_as_torchscript` into `scripts/export_sac_torchscript.py` with a standalone
    `--checkpoint` CLI; documented + test-guarded the `dynamo=False` legacy-ONNX fallback. Note:
    GitHub issue #81.)
    18 (SampleFactory training backend — async PPO, chase example, TorchScript→ncnn export,
    headless smoke; committed golden-inference regression `test_chase_sf_golden_inference.gd` +
    `models/chase_sf_policy.ncnn.*` fixture added in #79).
    49 (in-editor Policy Debugger — drop-in PolicyDebugOverlay node + inference_step signal on
    controllers + pure PolicyDebug formatter; live obs/action-probs/identity/get_debug_status overlay,
    auto-discovery + F3 toggle + debug-build gate; headless helper/overlay/emit tests + chase debug
    scene),
    GitHub #232 (Policy Debugger on crowd scenes — `NcnnCrowdController` emits a per-unit
    `inference_step` through each child agent (identity travels in the payload since units share one
    controller; overlay prefers payload identity); `chase_crowd.tscn` shows one live block per crowd
    unit under F3; per-unit emit test + overlay structure regression. Note: GitHub issue #232.),
    GitHub #111 (PettingZoo `ParallelEnv` interop adapter — `GodotParallelEnv` in
    `scripts/godot_pettingzoo_env.py` provides `GDRLPettingZooEnv` functionality without depending on
    the upstream class; `train_pettingzoo.sh` drives multi-policy PPO one learner per `agent_policy_names`
    each actor → TorchScript → ncnn; conformance proven via PettingZoo's `parallel_api_test`;
    live full training run shipped as #118).
    GitHub #118 (PettingZoo live-trained two-policy regression — full multi-policy run through
    `train_pettingzoo.sh`, committed `models/pettingzoo_{seeker,hider}.ncnn.*` fixtures,
    `test_pettingzoo_golden_inference.gd` golden + `trained_pettingzoo_eval.tscn` LOS behavioral
    check reusing the multipolicy checker. Note: GitHub issue #118.)
    GitHub #110 (RLlib training backend — stock Ray/RLlib PPO on the new API stack over the
    godot_rl wire via a custom gymnasium adapter (`GodotRLlibEnv` in `scripts/train_rllib.py`;
    the stock `RayVectorGodotEnv` is old-API-stack only); shares `.venv-train` since #126
    (gymnasium 1.2.2, godot-rl `--no-deps`); RLModule actor → TorchScript →
    `export_to_ncnn.py`; guarded end-to-end smoke in `run_tests.sh` + committed
    golden-inference fixture `models/chase_rllib_policy.ncnn.*` +
    `test_chase_rllib_golden_inference.gd`. Note: GitHub issue #110.)
    9 partial (socket
    timeout + per-agent `info`; `terminated`/`truncated` blocked upstream).
  - **Newer items surfaced this work:** 23 (deploy-side inference gap: batched multi-agent
    inference; 21/22/24 — continuous/multi-key actions, recurrent/LSTM, VecNormalize parity — now
    done) and 25 (Asset Library release —
    move the GDExtension + prebuilt binaries into the addon and submit).

## The moat (why this beats godot_rl + Unity)

ncnn statically linked via C++ enables: web/WASM deployment (godot_rl's ONNX/.NET can't),
console deployment (no .NET cert issues), INT8 quantization game-side, **async inference**
(`NcnnRunner.run_inference_async` + `inference_completed` signal, off-thread forward pass — #19),
thread-parallel batched crowd inference (`run_inference_batch` + `NcnnCrowdController`, one shared `Net`),
LOD policy switching (`NcnnLODRunner` — cheap reflex net every frame, accurate net every N / on state
change, #21), **native in-engine ES training** (`ESTrainer` — no Python/socket/backprop, runs on every
deploy target incl. web, the checkpoint IS the deploy artifact, #131), **native per-step discrete
action masking at deploy** (`ActionDecode.decode_actions` → `InferenceMath.apply_action_mask`, `-6e4`
fp16-safe sentinel — an ONNX/.NET server can't mask per-step without custom glue, #385), and Godot-native ideas (Signal→Reward, `NavMeshSensor2D/3D` (navigable path obs, #20), `AnimationPolicyAdapter`
— policy actions → `AnimationTree` blend params, #22) — none replicable by
a Python-server framework or a managed-runtime one. Lead with these in all docs.
