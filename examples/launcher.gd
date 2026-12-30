extends Control
# Demo launcher (#226): the examples project's main_scene. Lists the runnable PLAY scenes (the ones
# that ship a trained ncnn net and run standalone) with a one-line description, so a user opening the
# project and pressing F5 lands on a menu instead of guessing which of the 4-12 .tscn files per
# example is safe to run (training scenes hang waiting for a Python trainer; world/sub-scenes aren't
# meant to run alone). Curated by hand — it's a showcase, not auto-discovery. Press a button to run;
# demo_nav's on-screen "Menu" button (and Escape on desktop) returns here — the button
# is what makes "back to menu" work on a web export, where the browser eats Escape.

# [scene path, title, one-line description]. Only standalone play scenes (committed net, no trainer).
const DEMOS := [
	["res://examples/chase_the_target/chase_the_target.tscn", "Chase the Target (2D)", "Discrete-action agent catches a moving target — the hello-world."],
	["res://examples/chase_the_target/evolution_lab.tscn", "Evolution Lab (train LIVE)", "Watch a net LEARN chase in-engine — 8 worlds evolving + the best net deployed live. No Python (#131)."],
	["res://examples/chase_the_target/chase_the_target_debug.tscn", "Live Policy Swap (Chase)", "Hot-swap fully- vs partially-trained nets from a dropdown — see the learning gradient, same scene, native ncnn, no Python (F3 for obs/actions)."],
	["res://examples/seek_target/seek_target.tscn", "Seek & Avoid (sensor-only)", "Reach the goal, dodge the patrolling hazard — obs is ONE RelativePositionSensor2D; net trained in-engine by CMA-ES."],
	["res://examples/chase_the_target/chase_rays.tscn", "Chase with Obstacles (NumPy-trained)", "Trained 100% OUTSIDE the engine (analytic-ray twin, #364); deployed vs real physics raycasts."],
	["res://examples/chase_the_target/chase_memory.tscn", "Memory Chase (LSTM)", "The target BLINKS out of the observation — a RecurrentPPO LSTM keeps homing from MEMORY while blind (#378)."],
	["res://examples/rover_3d/rover_3d.tscn", "Rover (3D)", "Discrete-action 3D rover navigating to a goal."],
	["res://examples/ball_chase/ball_chase.tscn", "Ball Chase (2D, SAC)", "Continuous-control agent chases a ball (Soft Actor-Critic)."],
	["res://examples/fly_by/fly_by.tscn", "Fly By (3D, PPO)", "Continuous-control plane (pitch/turn), DiagGaussian sampling."],
	["res://examples/visual_chase/visual_chase.tscn", "Visual Chase (CNN)", "Chase from PIXELS ONLY — a CNN over a code-rasterized frame."],
	["res://examples/3dball/ball_balance.tscn", "3DBall (Unity parity)", "Balance a ball on a tilting platform (continuous)."],
	["res://examples/gridworld/gridworld.tscn", "GridWorld (Unity parity)", "Navigate an 8x8 grid to the goal, avoid pits (GridSensor2D + action masking)."],
	["res://examples/go_to_goal/go_to_goal.tscn", "Go To Goal (goal-conditioned)", "One policy reaches whichever target is signaled — a goal-conditioned net (#386)."],
	["res://examples/hide_and_seek/hide_and_seek_multipolicy.tscn", "Hide & Seek (multi-policy)", "Two distinct trained policies — seeker vs hider."],
	["res://examples/coop_collect/coop_collect.tscn", "Coop Collect (MA-POCA)", "Two agents share a reward and split up to collect items."],
	["res://examples/quadruped_walk/quadruped_walk_track.tscn", "Quadruped Walk (locomotion)", "Code-built quadruped walks the 40m course to the finish; swap in its early and partly trained nets (Jolt)."],
	["res://examples/quadruped_walk/quadruped_hurdles_track.tscn", "Quadruped Hurdles", "Quadruped runs and clears hurdles (raycast perception + curriculum)."],
	["res://examples/quadruped_walk/quadruped_jump_track.tscn", "Quadruped Jump (solid walls)", "PHYSICALLY-SOLID hurdles — the quadruped genuinely leaps a 0.3-0.5m wall (#286)."],
	["res://examples/quadruped_walk/hexapod_walk_track.tscn", "Hexapod Walk (6-leg)", "Many-legged morphology — same reward, heads for the 40m finish."],
	["res://examples/quadruped_walk/quadruped_race.tscn", "Generation Race", "500k vs 2.5M vs 6M training generations race — the learning arc."],
]

# Built so a headless smoke can assert the curated list without instancing the UI.
func demo_scenes() -> Array:
	var out: Array = []
	for d in DEMOS:
		out.append(d[0])
	return out

const DemoNav = preload("res://examples/demo_nav.gd")

func _ready() -> void:
	_ensure_nav.call_deferred()
	var scroll := ScrollContainer.new()
	scroll.set_anchors_preset(Control.PRESET_FULL_RECT)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED  # let the row fill width
	add_child(scroll)

	var row := HBoxContainer.new()
	row.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.alignment = BoxContainer.ALIGNMENT_CENTER  # centers the fixed-width column
	scroll.add_child(row)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 10)
	vbox.custom_minimum_size = Vector2(640, 0)
	row.add_child(vbox)

	var title := Label.new()
	title.text = "Godot Native RL — Demos   (Menu or Esc returns here)"
	title.add_theme_font_size_override("font_size", 28)
	vbox.add_child(title)

	for d in DEMOS:
		var path: String = d[0]
		var btn := Button.new()
		btn.text = "%s\n    %s" % [d[1], d[2]]
		btn.add_theme_font_size_override("font_size", 18)
		btn.alignment = HORIZONTAL_ALIGNMENT_LEFT
		btn.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		btn.disabled = not ResourceLoader.exists(path)  # gray out any missing scene rather than crash
		btn.pressed.connect(func() -> void: _run(path))
		vbox.add_child(btn)

# The way back from a demo. The packaged examples project registers demo_nav as an autoload; the web
# demo is exported from the repo project, which has none, so visitors were stuck in the first demo
# they opened (browsers keep Escape). Added to the root so it survives scene changes.
func _ensure_nav() -> void:
	var root := get_tree().root
	if root.get_node_or_null("DemoNav") != null:
		return
	var nav := DemoNav.new()
	nav.name = "DemoNav"
	root.add_child(nav)

func _run(path: String) -> void:
	if ResourceLoader.exists(path):
		get_tree().change_scene_to_file(path)
