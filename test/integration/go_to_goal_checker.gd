extends "res://test/integration/trained_checker_base.gd"
# Two-mode GoToGoal behavioral gate (#386): the M2 goal-conditioning proof.
#
# require_goal = true (trained net, goal channel live): the net must demonstrably FOLLOW the
# signal — enough signaled goals, ALL 3 distinct target ids reached (one policy, many goals),
# and wrong touches bounded to half the goals (2:1 goals:wrong; chance with 3 targets is ~1:2,
# so this is ~4x better than luck).
#
# require_goal = false (SAME committed net, GoalSensor.goal_blind = true zeroes the channel):
# the blind control must FAIL that bar — it cannot know which target is signaled, so signaled
# goals collapse to ~1-in-3 luck. It passes iff the trained criteria are NOT met, proving the
# goal channel is load-bearing (the chase_memory ablate_memory pattern).
#
# Measured on one uninterrupted 5400-frame round, actions sampled (goals/wrong/by_id), retrained
# 1.5M-step net, 2026-12-30:
#   trained: seed 42: 52/5/[19,19,14]  7: 40/2/[7,15,18]  3: 53/1/[20,14,19]  11: 45/4/[20,12,13]  99: 47/9/[11,16,20]
#   blind:   seed 42: 7/25/[1,5,1]     7: 2/29/[0,1,1]    3: 0/28/[0,0,0]     11: 2/4/[1,1,0]      99: 3/17/[0,2,1]
# min_goals 20 is half the worst trained run and about three times the best blind one. Sampling
# matters: with argmax the same net still froze in 2 of 8 long rounds (#390).

@export var require_goal := true  ## true = trained gate; false = goal-blind ablation control
@export var min_goals := 20  ## trained must reach at least this many SIGNALED goals
@export var min_distinct_ids := 3  ## trained must reach this many DISTINCT target ids
@export var max_wrong_ratio := 0.5  ## wrong touches must stay under this fraction of goals
## Longest stretch without a signaled goal (#390). The first shipped net froze whenever target 3 was
## signaled, and the 1000-frame reset hid it. The trained scene therefore plays ONE uninterrupted
## round. The arena diagonal takes ~240 frames, so 900 is several crossings. 0 = off.
@export var max_gap_frames := 0

var _last_goals := 0
var _last_goal_frame := 0
var _longest_gap := 0

func _physics_process(delta: float) -> void:
	if _game != null:
		var goals := int(_game.goals_reached)
		if goals != _last_goals:
			_last_goals = goals
			_last_goal_frame = _frames
		_longest_gap = maxi(_longest_gap, _frames - _last_goal_frame)
	super._physics_process(delta)

func _never_froze() -> bool:
	return max_gap_frames <= 0 or _longest_gap <= max_gap_frames

func _distinct_ids() -> int:
	var n := 0
	for c in _game.goals_reached_by_id:
		if int(c) > 0:
			n += 1
	return n

func _follows_signal() -> bool:
	var goals := int(_game.goals_reached)
	return goals >= min_goals \
		and _distinct_ids() >= min_distinct_ids \
		and float(_game.wrong_touches) <= float(goals) * max_wrong_ratio \
		and _never_froze()

func _label() -> String:
	return "GOTOGOAL TRAINED" if require_goal else "GOTOGOAL BLIND"

func _passed() -> bool:
	if require_goal:
		return _follows_signal()
	# Blind control: the ablated net must NOT match the trained bar — if it does, the goal
	# channel was not load-bearing and this regression MUST fail loud.
	return not _follows_signal()

func _report() -> String:
	return "goals=%d wrong=%d by_id=%s distinct=%d longest_gap=%d in %d frames" % [
		int(_game.goals_reached), int(_game.wrong_touches),
		str(_game.goals_reached_by_id), _distinct_ids(), _longest_gap, _frames]
