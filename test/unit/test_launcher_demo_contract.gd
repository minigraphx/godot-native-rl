extends SceneTree
# Every demo in the launcher keeps the promises a web visitor relies on (#387):
#   - F3 / the on-screen button opens the policy debug view, in release exports too (#394)
#   - a RoundHud explains resets, unless the scene has its own countdown (#393)
#   - nets trained at 4 frames per decision are deployed at 4 where it matters (#388, #389)
# Scenes are instantiated WITHOUT entering the tree: no model load, no inference.

const Harness = preload("res://test/harness.gd")
const Launcher = preload("res://examples/launcher.gd")
const OVERLAY := "res://addons/godot_native_rl/debug/policy_debug_overlay.gd"
const ROUND_HUD := "res://addons/godot_native_rl/debug/round_hud.gd"
const SYNC := "res://addons/godot_native_rl/sync.gd"

# Both draw their own progress display; the Evolution Lab trains live and has no policy to inspect.
const NO_OVERLAY := ["res://examples/chase_the_target/evolution_lab.tscn"]
const NO_ROUND_HUD := ["res://examples/chase_the_target/evolution_lab.tscn",
	"res://examples/quadruped_walk/quadruped_race.tscn"]

# Jolt gaits and other nets trained at 4: at the Sync default of 8 the walker falls every round.
const TRAINED_AT_4 := [
	"res://examples/quadruped_walk/quadruped_walk_track.tscn",
	"res://examples/quadruped_walk/quadruped_race.tscn",
	"res://examples/quadruped_walk/quadruped_hurdles_track.tscn",
	"res://examples/quadruped_walk/quadruped_hurdles_bypass_track.tscn",
	"res://examples/quadruped_walk/quadruped_jump_track.tscn",
	"res://examples/quadruped_walk/hexapod_walk_track.tscn",
	"res://examples/fly_by/fly_by.tscn",
	"res://examples/3dball/ball_balance.tscn",
	"res://examples/go_to_goal/go_to_goal.tscn",
	"res://test/integration/quadruped_trained_scene.tscn",
	"res://test/integration/quadruped_race_scene.tscn",
	"res://test/integration/quadruped_hurdles_trained_scene.tscn",
	"res://test/integration/quadruped_jump_trained_scene.tscn",
	"res://test/integration/hexapod_trained_scene.tscn",
]

func _initialize() -> void:
	var h := Harness.new()
	var launcher := Launcher.new()
	var demos: Array = launcher.demo_scenes()
	launcher.free()
	for path in demos:
		var root: Node = (load(path) as PackedScene).instantiate()
		if not path in NO_OVERLAY:
			var overlays := _with_script(root, OVERLAY)
			h.assert_eq(overlays.size(), 1, "%s has one debug overlay" % path)
			if overlays.size() == 1:
				h.assert_true(not overlays[0].debug_build_only, "%s overlay works in release exports" % path)
				h.assert_true(overlays[0].show_button, "%s overlay has an on-screen button" % path)
		if not path in NO_ROUND_HUD:
			h.assert_eq(_with_script(root, ROUND_HUD).size(), 1, "%s has one RoundHud" % path)
		root.free()
	for path in TRAINED_AT_4:
		var root: Node = (load(path) as PackedScene).instantiate()
		var syncs := _with_script(root, SYNC)
		h.assert_eq(syncs.size(), 1, "%s has one Sync" % path)
		if syncs.size() == 1:
			h.assert_eq(syncs[0].action_repeat, 4, "%s deploys at its trained rate" % path)
		root.free()
	h.finish(self)

func _with_script(node: Node, script_path: String) -> Array:
	var out: Array = []
	var s: Variant = node.get_script()
	if s != null and s.resource_path == script_path:
		out.append(node)
	for c in node.get_children():
		out.append_array(_with_script(c, script_path))
	return out
