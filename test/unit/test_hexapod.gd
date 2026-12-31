extends SceneTree
# Unit test for the #60 M3 hexapod morphology: the 6-leg rig builds with the right structure, and
# the shared (leg-count-agnostic) game + agent report hexapod dims (12 joints, 6 feet, 39-dim obs,
# 12 motors). Reuses the quadruped game/agent — only the builder differs.

const Harness = preload("res://test/harness.gd")
const Builder = preload("res://examples/quadruped_walk/hexapod_builder.gd")
const Game = preload("res://examples/quadruped_walk/hexapod_game.gd")
const Agent = preload("res://examples/quadruped_walk/quadruped_agent.gd")

func _initialize() -> void:
	var h = Harness.new()

	# --- builder structure ---
	var holder := Node3D.new()
	get_root().add_child(holder)
	var rig: Dictionary = Builder.build(holder)
	h.assert_eq(rig["joints"].size(), 12, "12 hinge joints (6 legs x 2)")
	h.assert_eq(rig["uppers"].size(), 6, "6 upper segments")
	h.assert_eq(rig["lowers"].size(), 6, "6 lower segments")
	h.assert_eq(rig["feet"].size(), 6, "6 feet")
	h.assert_true(rig["torso"] is RigidBody3D, "torso is a RigidBody3D")

	# --- game reports hexapod dims via the shared leg-count-agnostic surface ---
	var finish := Marker3D.new()
	finish.position = Vector3(0, 0, 40)
	get_root().add_child(finish)
	var game = Game.new()
	get_root().add_child(game)
	game.set_finish(finish)
	game.build_now()
	h.assert_eq(game.joint_count(), 12, "game: 12 joints")
	h.assert_eq(game.joint_angles().size(), 12, "game: 12 joint angles")
	h.assert_eq(game.joint_velocities().size(), 12, "game: 12 joint velocities")
	h.assert_eq(game.foot_contacts().size(), 6, "game: 6 foot contacts")

	# --- shared agent reports hexapod action/obs dims ---
	var agent = Agent.new()
	get_root().add_child(agent)
	agent.set_game(game)
	h.assert_eq(agent.get_action_space()["motors"]["size"], 12, "agent: 12 motors")
	h.assert_eq(agent.expected_obs_size(), 39, "agent: 39-dim obs (5*6 + 9)")

	# --- The hexapod knows its heading and has a wide stance (#392) ---
	# It used to fall by rolling sideways after turning off course: the finish direction and the tilt
	# were world-frame, so the net could not tell that it had turned.
	var hex = Game.new()
	get_root().add_child(hex)
	hex.build_now()
	var goal := Marker3D.new()
	goal.position = Vector3(0, 0, 40)
	get_root().add_child(goal)
	hex.set_finish(goal)
	var torso: RigidBody3D = hex._rig["torso"]
	var ahead: Array = hex.dir_to_finish()
	h.assert_true(ahead[2] > 0.99, "facing the finish: straight ahead, at full scale")
	torso.rotation = Vector3(0, PI / 2.0, 0)
	var turned: Array = hex.dir_to_finish()
	h.assert_true(absf(turned[2]) < 0.01 and turned[0] < -0.99, "turned left: the finish is to its right")
	torso.rotation = Vector3(0, 0, 0.5)
	var rolled: Vector3 = hex.torso_up()
	torso.rotation = Vector3(0, 2.0, 0) # heading alone must not look like tilt
	h.assert_true(absf(rolled.x) > 0.4, "a roll shows up on the body's own side axis")
	h.assert_true(hex.torso_up().is_equal_approx(Vector3.UP), "turning does not look like tilting")
	torso.rotation = Vector3.ZERO
	hex.reset_positions()

	# Local positions: nodes are not inside the tree yet while _initialize runs.
	var lowers: Array = hex._rig["lowers"]
	h.assert_true(absf(lowers[0].position.x - lowers[1].position.x) > 1.3, "feet stand wide apart")

	# Training starts at random headings so it learns to steer back. The rig must turn as one piece.
	var before: float = (lowers[5].position - torso.position).length()
	var leg_before: Vector3 = lowers[5].position
	hex.start_yaw_jitter = 1.0
	hex.reset_positions()
	h.assert_true(absf(hex.dir_to_finish()[0]) > 0.001, "jitter turns the start heading")
	var after: float = (lowers[5].position - torso.position).length()
	h.assert_true(not lowers[5].position.is_equal_approx(leg_before), "the legs turn with the torso")
	h.assert_true(before > 0.5 and absf(before - after) < 0.001, "legs stay attached when the start heading turns")
	hex.free()
	goal.free()
	h.finish(self)
