class_name CoopCollectGame
extends Node2D

# Owns the Cooperative Collect world and one shared episode (MA-POCA scaffold, #30). All world
# mutation happens here in one prioritized _physics_process (runs BEFORE the agents via
# process_physics_priority), so the two agents never race on shared state: each agent only SETS its
# velocity and READS the cached team reward / collected / terminal state. The reward is a SHARED TEAM
# reward — both agents read the same per-frame value — which is the credit-assignment setting
# MA-POCA's centralized critic targets. Geometry is game-local (tile-offset-safe for ParallelArena2D).

const M = preload("res://examples/coop_collect/coop_collect_math.gd")

@export var arena_size := Vector2(1000, 600)
@export var move_speed := 300.0
@export var collect_radius := 40.0
@export var item_value := 1.0
@export var step_penalty := 0.01        ## flat per-frame penalty -> rewards finishing fast (coop pressure)
## Anti-redundancy coverage signal (#253): while items remain, subtract up to clump_weight from the
## shared team reward when the agents bunch within clump_radius, so dividing the map is optimal.
## Default 0.0 = OFF (team reward byte-identical) — the training scenes set it; deploy ignores reward.
@export var clump_weight := 0.0
@export var clump_radius := 250.0
## Dense nearest-item distance shaping (#275): per-frame team reward for closing in on the nearest
## uncollected items. 0 = OFF (team reward unchanged); the training world enables it so the actor can
## learn randomized collection (the sparse collect-only reward gives ~no gradient under random scatter).
@export var item_approach_weight := 0.0
@export var max_steps := 400            ## episode timeout (frames)
@export var item_norm := 1200.0         ## normalizer for relative-position obs
@export var item_count := 4
## Item spawn keep-out from the walls (#275). The default 60 scatters items across the whole arena
## (corners included) — too hard for a 2-agent team to clear in one episode under randomization. A
## larger margin keeps the randomized layout in the reachable central band, so the demo stays varied
## AND collectable. Train and deploy use the SAME value so the net isn't asked to generalize off-dist.
@export var spawn_margin := 60.0
@export var seed_value := 12345         ## deterministic item layout (seeded)
## Re-randomize the item layout each episode (play/showcase). Default false keeps the seeded,
## reproducible layout that training, replays, and the golden/behavioral regressions depend on.
@export var randomize_items := false
@export var agent_a_body_path: NodePath
@export var agent_b_body_path: NodePath
# Early-finish "bank and leave" mode (#30 M3). Off by default -> M2 behavior is byte-identical.
@export var early_finish := false
@export var bank_width := 120.0         ## right-edge bank zone width
@export var bank_bonus := 0.3           ## one-time shared bonus when an agent banks (gated on a team contribution)

var _bodies: Array[Node2D] = []
var _vels: Array[Vector2] = [Vector2.ZERO, Vector2.ZERO]
var _items: Array[Vector2] = []
var _collected: Array = []
var _banked: Array = [false, false]   ## per-agent: has this agent banked out and left?
var _step := 0
var _team_reward := 0.0   ## team reward produced THIS frame (read identically by every agent)
var _terminal := false
var _pending_reset := false
var _rng := RandomNumberGenerator.new()

func _ready() -> void:
	process_physics_priority = -10  # run before the agents so cached state reflects this frame
	var a := get_node_or_null(agent_a_body_path) as Node2D
	var b := get_node_or_null(agent_b_body_path) as Node2D
	_bodies = [a, b]
	# Seed once: a fixed seed gives the reproducible layout training/tests need; randomize_items
	# (play scene only) draws a fresh seed so each run — and each episode — varies.
	if randomize_items:
		_rng.randomize()
	else:
		_rng.seed = seed_value
	_spawn_items()
	reset_positions()

func _spawn_items() -> void:
	# Layout from the current RNG state (seeded for reproducibility, or randomized for the showcase).
	_items.assign(M.item_layout(_rng, item_count, arena_size, spawn_margin))
	_collected = []
	_collected.resize(item_count)
	_collected.fill(false)

func reset_positions() -> void:
	# Play/showcase: lay out a fresh field each episode so it's not the same scene every time.
	# Seeded mode never re-spawns here, so its per-episode behavior stays byte-identical.
	if randomize_items:
		_spawn_items()
	# Agents start clustered on the left so they must spread out to reach items efficiently.
	if _bodies[0] != null:
		_bodies[0].position = Vector2(80.0, arena_size.y * 0.4)
	if _bodies[1] != null:
		_bodies[1].position = Vector2(80.0, arena_size.y * 0.6)
	_collected.fill(false)
	_banked = [false, false]
	_step = 0
	_team_reward = 0.0
	_terminal = false

func _physics_process(delta: float) -> void:
	if _pending_reset:
		reset_positions()
		_pending_reset = false
		return
	# Nearest-item potential BEFORE moving (current positions, current collected set) — for the dense
	# distance shaping (#275). Measured against the SAME collected set before and after the move so a
	# collection's discrete drop never leaks into the movement-progress term.
	var nearest_before := M.sum_nearest_item_distance(active_agent_positions(), _items, _collected)
	# Integrate velocities (kinematic), clamp to bounds. A banked agent is inert (parked, no move).
	for i in range(_bodies.size()):
		if _bodies[i] == null:
			continue
		if early_finish and _banked[i]:
			continue
		_bodies[i].position = clamp_to_bounds(_bodies[i].position + _vels[i] * delta)
	# Nearest-item potential AFTER moving but BEFORE collection (same collected set) -> pure movement progress.
	var nearest_after := M.sum_nearest_item_distance(active_agent_positions(), _items, _collected)
	# Resolve collection against the ACTIVE agents' positions, compute the shared team reward.
	var newly := M.collect_step(_items, _collected, active_agent_positions(), collect_radius)
	# In early-finish mode the per-step time penalty scales with the number of ACTIVE agents, so a
	# done agent that banks out stops bleeding penalty for the team — which makes "collect, then bank"
	# the optimal cooperative policy and is what exercises posthumous credit (its earlier collecting
	# helped the team that keeps earning after it leaves). M2 mode: flat penalty, unchanged.
	var penalty := step_penalty
	if early_finish:
		penalty = step_penalty * float(active_agent_positions().size())
	_team_reward = M.team_step_reward(newly, item_value, penalty)
	# Coverage signal: discourage the agents bunching while items remain (clump_weight 0 -> no-op).
	var items_remaining := item_count - M.count_collected(_collected)
	_team_reward -= M.coverage_penalty(active_agent_positions(), items_remaining, clump_radius, clump_weight)
	# Dense distance shaping (#275): reward the team for CLOSING the gap to the nearest items this
	# frame. Potential-based (delta of a potential), normalized by the max the active agents could
	# close in one frame (n * move_speed * dt), so it telescopes over a trajectory and can't be farmed
	# by oscillating. item_approach_weight 0 -> no-op (deploy ignores reward; the training world sets it).
	var n_active := active_agent_positions().size()
	if item_approach_weight > 0.0 and n_active > 0:
		var max_close := float(n_active) * move_speed * delta
		var progress: float = (nearest_before - nearest_after) / max_close if max_close > 0.0 else 0.0
		_team_reward += item_approach_weight * clampf(progress, -1.0, 1.0)
	# Early-finish: an active agent in the bank zone (after a team contribution) banks out, parks,
	# and adds a one-time bank bonus to the shared team reward. Its earlier collecting actions still
	# get credit for the team reward earned AFTER it leaves (posthumous credit — the trainer masks it).
	if early_finish:
		var collected_n := M.count_collected(_collected)
		for i in range(_bodies.size()):
			if _bodies[i] == null or _banked[i]:
				continue
			if M.should_bank(M.in_bank_zone(_bodies[i].position, arena_size.x, bank_width), collected_n, _banked[i]):
				_banked[i] = true
				_vels[i] = Vector2.ZERO
				_team_reward += bank_bonus
	_step += 1
	var done := M.all_collected(_collected) or _step >= max_steps
	if early_finish:
		done = done or M.all_banked(_banked)
	_terminal = done

func clamp_to_bounds(pos: Vector2) -> Vector2:
	return Vector2(clampf(pos.x, 0.0, arena_size.x), clampf(pos.y, 0.0, arena_size.y))

# --- Velocity setters (called by agents; applied next physics frame) ---
func set_agent_velocity(idx: int, v: Vector2) -> void:
	if idx >= 0 and idx < _vels.size():
		_vels[idx] = v

# --- Cached-state getters (read by agents) ---
func agent_positions() -> Array:
	var out: Array = []
	for b in _bodies:
		out.append(b.position if b != null else Vector2.ZERO)
	return out

# Positions of agents still in play (banked agents don't collect). In M2 mode (no banking) this is
# all agents, so collection is unchanged.
func active_agent_positions() -> Array:
	var out: Array = []
	for i in range(_bodies.size()):
		if _bodies[i] == null:
			continue
		if early_finish and _banked[i]:
			continue
		out.append(_bodies[i].position)
	return out

# Per-agent active flag (false once banked). Always true in M2 mode.
func agent_active(idx: int) -> bool:
	if idx < 0 or idx >= _banked.size():
		return true
	return not (early_finish and _banked[idx])

func banked() -> Array:
	return _banked

func agent_pos(idx: int) -> Vector2:
	return _bodies[idx].position if (idx >= 0 and idx < _bodies.size() and _bodies[idx] != null) else Vector2.ZERO

func teammate_pos(idx: int) -> Vector2:
	return agent_pos(1 - idx)  # 2-agent team

func items() -> Array:
	return _items

func collected() -> Array:
	return _collected

func team_reward() -> float:
	return _team_reward

func all_collected() -> bool:
	return M.all_collected(_collected)

func is_terminal() -> bool:
	return _terminal

func request_reset() -> void:
	_pending_reset = true

# --- Cosmetic visualizer (deploy/play scenes only) ---
# Drawing never touches observations, physics, rewards, or training — a headless trainer simply
# renders nothing. Mirrors the chase/ball_chase visualizer pattern so coop_collect has a watchable
# play scene (#228): two colored agents collecting gold items, dimmed once collected.
const _COL_A := Color(0.25, 0.85, 0.95)    # agent A — cyan
const _COL_B := Color(0.95, 0.45, 0.85)    # agent B — magenta
const _COL_ITEM := Color(0.98, 0.80, 0.25) # uncollected item — gold
const _COL_DONE := Color(0.30, 0.35, 0.40) # collected item — dim

func _process(_delta: float) -> void:
	queue_redraw()

func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, arena_size), Color(0.08, 0.12, 0.17), true)
	draw_rect(Rect2(Vector2.ZERO, arena_size), Color(0.28, 0.42, 0.55), false, 2.0)
	if early_finish:
		var bx := arena_size.x - bank_width
		draw_rect(Rect2(Vector2(bx, 0.0), Vector2(bank_width, arena_size.y)), Color(0.20, 0.45, 0.30, 0.35), true)
	var its := items()
	var done := collected()
	for i in range(its.size()):
		var is_done: bool = i < done.size() and done[i]
		draw_circle(its[i], 6.0 if is_done else 14.0, _COL_DONE if is_done else _COL_ITEM)
	draw_circle(agent_pos(0), 16.0, _COL_A)
	draw_circle(agent_pos(1), 16.0, _COL_B)
