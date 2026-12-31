extends SceneTree
# Golden inference regression for the shipped hexapod walk ncnn model (#60 M3 — continuous control:
# 12 hinge-motor action means from a 39-dim obs). Fixed obs -> recorded baseline within tolerance;
# guards the runner / TorchScript->ncnn conversion / model file. Retrained? Flip RECORD=true, rerun,
# paste the printed GOLDEN intentionally.

const Harness = preload("res://test/harness.gd")
const PARAM := "res://examples/quadruped_walk/models/hexapod_walk.ncnn.param"
const BIN := "res://examples/quadruped_walk/models/hexapod_walk.ncnn.bin"

const RECORD := false

func _obs(pattern: Array, last: float) -> Array:
	var o: Array = []
	while o.size() < 38:
		o.append_array(pattern)
	o.resize(38)
	o.append(last)
	return o

func _initialize() -> void:
	var h := Harness.new()
	var OBS := [_obs([0.0], 0.0), _obs([0.1, -0.1], 1.0), _obs([-0.2, 0.15], 0.5)]
	var GOLDEN := [
		[1.87008, 1.5379, 0.571758, 1.54661, 1.0058, -0.236797, 1.62521, -1.82529, -1.48706, 0.54622, -0.0808867, 1.9817],
		[3.0149, 1.9881, 0.712631, 1.87874, -0.299596, 1.211, 0.701632, -0.685813, -1.25189, 0.0331684, -2.14681, -0.202928],
		[5.03842, 1.78045, -0.202087, 2.07122, 1.53184, -0.953382, 1.37106, -2.14867, -1.302, 1.83237, 0.318789, 1.5876],
	]
	var runner := NcnnRunner.new()
	runner.input_blob_name = "in0"
	runner.output_blob_name = "out0"
	var ok := runner.load_model(ProjectSettings.globalize_path(PARAM), ProjectSettings.globalize_path(BIN))
	h.assert_true(ok, "hexapod model loads")
	if ok:
		for i in range(OBS.size()):
			var out := runner.run_inference(PackedFloat32Array(OBS[i]))
			if RECORD:
				print("GOLDEN_%d = %s" % [i, JSON.stringify(Array(out))])
				continue
			var golden: Array = GOLDEN[i]
			h.assert_eq(out.size(), golden.size(), "case %d output size (12 motor means)" % i)
			var close := true
			for j in range(min(out.size(), golden.size())):
				# rtol/atol 5e-2: strong policy -> larger logits -> more cross-platform drift (macOS
				# arm64 baseline vs Linux x86 CI) than the quadruped; same continuous-mean approach.
				if absf(out[j] - float(golden[j])) > 5e-2 * absf(float(golden[j])) + 5e-2:
					close = false
			h.assert_true(close, "case %d outputs within tolerance of golden" % i)
	runner.free()
	h.finish(self)
