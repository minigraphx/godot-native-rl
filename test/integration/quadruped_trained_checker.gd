extends Node
# Drives the quadruped under ncnn inference and asserts the trained policy actually moves the
# creature FORWARD (toward the finish at +Z) — the behavioral "it walks" regression. NcnnSync
# (control_mode=2) drives infer_and_act; we just observe the torso's max forward reach across the
# run (the agent resets the world on each fall, so we track the best single-episode advance).

@export var game_path: NodePath
@export var agent_path: NodePath
@export var frames_to_run := 1200
@export var min_forward := 3.0   ## torso must reach at least this far in +Z in some episode
## Robust alternative criterion (#288, same spirit as #214): a competent gait sustains forward
## velocity even in the runner-hardware-dependent Jolt realization that caps max_forward short
## (observed bit-identical 17.61 m @ 0.888 m/s on some 4.6.3 CI machines). A collapsed gait
## averages ~0.04 m/s and an untrained one ~0, so either bar passing means "it walks".
@export var min_mean_velocity := 0.6
## > 0: count whole rounds instead of distance (needs finish_bonus > 0 on the agent). At least this
## many must reach the finish, and at least `min_finish_rate` of all finished-or-fallen rounds. One
## lucky run cannot pass this, which is how a mostly-falling hexapod used to get through (#392).
@export var min_finishes := 0
@export var min_finish_rate := 0.6

var _game
var _agent
var _frames := 0
var _max_forward := 0.0
var _max_radial := 0.0
var _min_dist := 1e20
var _vel_sum := 0.0
var _finishes := 0
var _falls := 0

func _ready() -> void:
	_game = get_node_or_null(game_path)
	_agent = get_node_or_null(agent_path)
	if _game == null or _agent == null:
		_fail("missing game/agent")

func _physics_process(_delta: float) -> void:
	if _game == null or _agent == null:
		return
	if _agent._ncnn_runner == null or not _agent._ncnn_runner.is_model_loaded():
		_fail("ncnn model not loaded")
		return
	var p: Vector3 = _game.torso_pos()
	_max_forward = maxf(_max_forward, p.z)
	_max_radial = maxf(_max_radial, Vector2(p.x, p.z).length())
	_min_dist = minf(_min_dist, _game.distance())
	_vel_sum += _game.forward_velocity()
	match _agent.get_round_outcome():
		"Reached the finish!": _finishes += 1
		"Fell over": _falls += 1
	_frames += 1
	if _frames >= frames_to_run:
		var mean_vel := _vel_sum / float(_frames)
		print("DIAG: max_forward=%.2f  max_radial=%.2f  min_dist=%.2f  mean_fwd_vel=%.3f" % [_max_forward, _max_radial, _min_dist, mean_vel])
		if min_finishes > 0:
			var rate := float(_finishes) / float(maxi(_finishes + _falls, 1))
			var summary := "%d rounds finished, %d falls in %d frames" % [_finishes, _falls, _frames]
			if _finishes >= min_finishes and rate >= min_finish_rate:
				print("TRAINED QUADRUPED PASSED (%s)" % summary)
				get_tree().quit(0)
			else:
				_fail("%s (need %d finishes at a rate of %.2f)" % [summary, min_finishes, min_finish_rate])
			return
		if _max_forward >= min_forward:
			print("TRAINED QUADRUPED PASSED (max forward = %.2f m in %d frames)" % [_max_forward, _frames])
			get_tree().quit(0)
		elif mean_vel >= min_mean_velocity:
			print("TRAINED QUADRUPED PASSED (sustained %.3f m/s over %d frames; max forward %.2f m — alternate gait realization, #288)" % [mean_vel, _frames, _max_forward])
			get_tree().quit(0)
		else:
			_fail("max forward only %.2f m (need %.2f) AND mean fwd vel %.3f m/s (need %.3f) in %d frames" % [_max_forward, min_forward, mean_vel, min_mean_velocity, _frames])

func _fail(reason: String) -> void:
	printerr("TRAINED QUADRUPED FAILED: %s" % reason)
	get_tree().quit(1)
