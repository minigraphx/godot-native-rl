extends CanvasLayer

# RoundHud (#393): a drop-in for play scenes that explains resets to a viewer — which round is
# running, how long until it restarts, and why the last one ended. Without it an episode reset looks
# like the agent teleporting for no reason.
#
# Display only: it watches the controller's `n_steps` and never writes to the agent or the game, so
# observations, actions and episodes are unchanged. A drop in `n_steps` is a new round.
#
# With `agent_path` empty it follows the first controller in the scene. Two optional agent methods
# refine what it shows (duck-typed, no base-class change):
#   get_round_limit() -> int       frames per round, when the GAME owns the time limit
#   get_round_outcome() -> String  why the round just ended, e.g. "Fell over"; "" = no special reason

const TIME_UP := "Time up"
const ENDED_EARLY := "Round over"
const BANNER_SECONDS := 1.8
const PANEL_TOP_PX := 10

@export var agent_path: NodePath = ^""
## Rounds shorter than this update the status line only — a banner every second would strobe.
@export var min_banner_round_seconds := 2.0

var _agent: Node = null
var _round := 1
var _prev_steps := 0
var _last_reason := ""
var _banner := ""
var _banner_left := 0.0
var _status_label: Label = null
var _banner_label: Label = null

# --- Pure helpers (unit-tested) ---
static func seconds_left(steps: int, limit: int, ticks_per_second: int) -> int:
	return ceili(maxi(0, limit - steps) / float(maxi(1, ticks_per_second)))

# `steps` is the last count seen before the reset. Controllers reset on the frame AFTER reaching
# reset_after, games with their own limit on the frame that reaches it — hence the +1.
static func end_reason(steps: int, limit: int, outcome: String) -> String:
	if not outcome.is_empty():
		return outcome
	return TIME_UP if steps + 1 >= limit else ENDED_EARLY

func _ready() -> void:
	process_physics_priority = 100  # after the agent, so a reset is seen on the frame it happens
	layer = 91
	_build_ui()
	if _agent == null:
		track(get_node_or_null(agent_path) if agent_path != ^"" else _find_controller(_scene_root()))
	if _agent == null:
		push_warning("RoundHud: no controller found; nothing to show.")

func track(agent: Node) -> void:
	_agent = agent
	_prev_steps = agent.n_steps if agent != null else 0

func tracked() -> Node:
	return _agent

func round_number() -> int:
	return _round

func banner_text() -> String:
	return _banner

func clear_banner() -> void:
	_banner = ""
	_banner_left = 0.0

func status_text() -> String:
	if not is_instance_valid(_agent):
		return ""
	var left := seconds_left(_agent.n_steps, _round_limit(), Engine.physics_ticks_per_second)
	var text := "Round %d   ·   resets in %d s" % [_round, left]
	if not _last_reason.is_empty():
		text += "   ·   last round: %s" % _last_reason
	return text

# Call once per physics frame, after the agent stepped.
func observe() -> void:
	if not is_instance_valid(_agent):
		return
	var steps: int = _agent.n_steps
	if steps < _prev_steps:
		var outcome := ""
		if _agent.has_method("get_round_outcome"):
			outcome = String(_agent.get_round_outcome())
		_last_reason = end_reason(_prev_steps, _round_limit(), outcome)
		_round += 1
		if _prev_steps >= min_banner_round_seconds * Engine.physics_ticks_per_second:
			_banner = "%s — starting round %d" % [_last_reason, _round]
			_banner_left = BANNER_SECONDS
	_prev_steps = steps

func _round_limit() -> int:
	if _agent.has_method("get_round_limit"):
		return int(_agent.get_round_limit())
	return int(_agent.reset_after)

func _physics_process(_delta: float) -> void:
	observe()

func _process(delta: float) -> void:
	if _status_label == null:
		return
	if _banner_left > 0.0:
		_banner_left -= delta
		if _banner_left <= 0.0:
			clear_banner()
	_status_label.text = status_text()
	_banner_label.text = _banner
	_banner_label.modulate.a = clampf(_banner_left / 0.4, 0.0, 1.0)

func _build_ui() -> void:
	var box := VBoxContainer.new()
	box.name = "Box"
	box.set_anchors_and_offsets_preset(Control.PRESET_CENTER_TOP)
	box.grow_horizontal = Control.GROW_DIRECTION_BOTH
	box.offset_top = PANEL_TOP_PX
	box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(box)
	var panel := PanelContainer.new()
	panel.size_flags_horizontal = Control.SIZE_SHRINK_CENTER
	panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	panel.self_modulate = Color(1, 1, 1, 0.85)
	box.add_child(panel)
	_status_label = Label.new()
	_status_label.add_theme_font_size_override("font_size", 16)
	panel.add_child(_status_label)
	_banner_label = Label.new()
	_banner_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_banner_label.add_theme_font_size_override("font_size", 30)
	_banner_label.add_theme_color_override("font_outline_color", Color.BLACK)
	_banner_label.add_theme_constant_override("outline_size", 8)
	box.add_child(_banner_label)

func _scene_root() -> Node:
	var node: Node = self
	while node.get_parent() != null:
		node = node.get_parent()
	return node

func _find_controller(node: Node) -> Node:
	if node.has_signal("inference_step") and "n_steps" in node and "reset_after" in node:
		return node
	for child in node.get_children():
		var found := _find_controller(child)
		if found != null:
			return found
	return null
