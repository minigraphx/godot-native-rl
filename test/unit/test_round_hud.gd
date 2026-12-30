extends SceneTree
# RoundHud (#393): tells a viewer which round is running, when it resets, and why the last one ended.
# Display only — it reads n_steps / reset_after and never writes to the agent.

const Harness = preload("res://test/harness.gd")
const RoundHud = preload("res://addons/godot_native_rl/debug/round_hud.gd")

class FakeAgent:
	extends Node
	signal inference_step(debug: Dictionary)
	var n_steps := 0
	var reset_after := 1000

class FakeGameLimitAgent:
	extends FakeAgent
	var outcome := ""
	func get_round_limit() -> int:
		return 300
	func get_round_outcome() -> String:
		return outcome

func _initialize() -> void:
	var h := Harness.new()

	# --- pure helpers ---
	h.assert_eq(RoundHud.seconds_left(0, 1000, 60), 17, "rounds up to whole seconds")
	h.assert_eq(RoundHud.seconds_left(940, 1000, 60), 1, "one second left")
	h.assert_eq(RoundHud.seconds_left(1000, 1000, 60), 0, "zero at the limit")
	h.assert_eq(RoundHud.seconds_left(1200, 1000, 60), 0, "never negative")
	h.assert_eq(RoundHud.end_reason(1000, 1000, ""), RoundHud.TIME_UP, "controller horizon is a time-out")
	h.assert_eq(RoundHud.end_reason(299, 300, ""), RoundHud.TIME_UP, "game-owned limit is a time-out")
	h.assert_eq(RoundHud.end_reason(120, 1000, ""), RoundHud.ENDED_EARLY, "early end without a reason")
	h.assert_eq(RoundHud.end_reason(120, 1000, "Fell over"), "Fell over", "the agent's own reason wins")

	# --- a time-out ---
	var agent := FakeAgent.new()
	get_root().add_child(agent)
	var hud := RoundHud.new()
	hud.track(agent)
	agent.n_steps = 400
	hud.observe()
	h.assert_eq(hud.status_text(), "Round 1   ·   resets in 10 s", "first round shows only the countdown")
	agent.n_steps = 1000
	hud.observe()
	agent.n_steps = 0
	hud.observe()
	h.assert_eq(hud.round_number(), 2, "a drop in n_steps starts the next round")
	h.assert_true(hud.status_text().contains("last round: Time up"), "says the last round timed out")
	h.assert_true(hud.banner_text().contains("Time up"), "a long round gets a banner")
	h.assert_eq(agent.n_steps, 0, "observing never changes the agent")

	# Rounds that end within a couple of seconds would make the banner strobe: status line only.
	agent.n_steps = 30
	hud.observe()
	hud.clear_banner()
	agent.n_steps = 0
	hud.observe()
	h.assert_eq(hud.round_number(), 3, "short rounds still count")
	h.assert_eq(hud.banner_text(), "", "no banner for a very short round")
	hud.free()

	# --- game-owned limit + reason (Hide & Seek, Coop Collect) ---
	var g := FakeGameLimitAgent.new()
	get_root().add_child(g)
	var hud2 := RoundHud.new()
	hud2.track(g)
	g.n_steps = 180
	hud2.observe()
	h.assert_true(hud2.status_text().contains("resets in 2 s"), "get_round_limit() overrides reset_after")
	g.outcome = "Hider caught"
	g.n_steps = 0
	hud2.observe()
	h.assert_true(hud2.status_text().contains("last round: Hider caught"), "get_round_outcome() is shown")
	hud2.free()

	# --- auto-discovery ---
	agent.free()
	var hud3 := RoundHud.new()
	get_root().add_child(hud3)
	hud3._ready()
	h.assert_true(hud3.tracked() == g, "finds the first controller in the scene")
	g.free()
	hud3.observe()  # must not crash once the agent is gone
	h.assert_eq(hud3.status_text(), "", "nothing shown without an agent")
	hud3.free()
	h.finish(self)
