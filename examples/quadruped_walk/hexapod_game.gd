extends "res://examples/quadruped_walk/quadruped_game.gd"
# The hexapod morphology (#60 M3): the quadruped's world and reward with a 6-leg rig.
#
# Its observation differs in two entries (#392). The quadruped reports the finish direction and the
# torso tilt in world axes, which hides the torso's heading: the hexapod drifted 20-60 degrees off
# course without being able to tell, then rolled over sideways. Here both are in the torso's own
# axes, so the policy can see that it has turned, and which of its sides is dropping.

const HexBuilder = preload("res://examples/quadruped_walk/hexapod_builder.gd")

# Steer at a point at least this far ahead, so the direction does not swing sideways at the line.
const MIN_LOOKAHEAD := 10.0

## Training only: each round starts turned by up to this many radians, so it learns to steer back.
@export var start_yaw_jitter := 0.0

func _make_rig() -> Dictionary:
	return HexBuilder.build(self)

# Unit direction to the finish, flat on the ground, in the torso's own axes (z = straight ahead).
func dir_to_finish() -> Array:
	if _finish == null:
		return [0.0, 0.0, 0.0]
	var d: Vector3 = _finish_pos() - torso_pos()
	var flat := Vector3(d.x, 0.0, maxf(d.z, MIN_LOOKAHEAD)).normalized()
	var local: Vector3 = _torso_basis().inverse() * flat
	return [local.x, local.y, local.z]

# World "up" in the torso's own axes: x = roll, z = pitch, unaffected by heading.
func torso_up() -> Vector3:
	return _torso_basis().inverse() * Vector3.UP

func reset_positions() -> void:
	super.reset_positions()
	if start_yaw_jitter <= 0.0 or _start_xform.is_empty():
		return
	# Turn the whole rig about the torso, so every leg stays attached.
	var turn := Basis(Vector3.UP, randf_range(-start_yaw_jitter, start_yaw_jitter))
	var pivot: Vector3 = _start_xform[0].origin
	var bodies := _bodies()
	for i in range(bodies.size()):
		var x: Transform3D = _start_xform[i]
		var turned := Transform3D(turn * x.basis, pivot + turn * (x.origin - pivot))
		var b: RigidBody3D = bodies[i]
		if b.is_inside_tree():
			b.global_transform = turned
		else:
			b.transform = turned
