# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "onnx==1.20.1", "onnxruntime==1.24.3"]
# ///
"""What an NPU makes of a model: uv run tools/half_precision.py wav2vec2 (or conformer)

Runs the model one operation at a time and rounds every result to a 16-bit float, whose largest number is 65504. Prints
how many symbols are still those of full precision, and which operations gave infinity or no number.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

kind = sys.argv[1]
assets = Path(__file__).parent.parent / "app/src/main/assets"
model = onnx.load(assets / f"{kind}-npu.onnx")
np.seterr(all="ignore")


def rounded(value):
    return value.astype(np.float16).astype(np.float32) if value.dtype == np.float32 else value


sound = np.fromfile(assets / f"{kind}.input", "<f4")
inputs = {"x": sound[None]} if kind == "wav2vec2" else {
    "audio_signal": sound.reshape(1, 80, -1), "length": np.array([sound.size // 80])}
values = {tensor.name: rounded(numpy_helper.to_array(tensor)) for tensor in model.graph.initializer}
values |= {tensor.name: rounded(inputs[tensor.name]) for tensor in model.graph.input if tensor.name in inputs}
uses = {}
for node in model.graph.node:
    for name in node.input:
        uses[name] = uses.get(name, 0) + 1

options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
options.log_severity_level = 4
overflows = []
for node in model.graph.node:
    needed = [name for name in dict.fromkeys(node.input) if name]
    given = [
        helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(values[name].dtype), values[name].shape)
        for name in needed
    ]
    made = [name for name in node.output if name]
    graph = helper.make_graph([node], "one", given, [helper.make_empty_tensor_value_info(name) for name in made])
    single = helper.make_model(graph, opset_imports=model.opset_import, ir_version=8)
    session = ort.InferenceSession(single.SerializeToString(), options, providers=["CPUExecutionProvider"])
    for name, value in zip(made, session.run(None, {name: values[name] for name in needed})):
        values[name] = rounded(value)
        if value.dtype == np.float32 and not np.isfinite(values[name]).all():
            overflows.append(node.op_type)
    for name in needed:
        uses[name] -= 1
        if uses[name] <= 0 and name != model.graph.output[0].name:
            values.pop(name, None)

best = values[model.graph.output[0].name][0].argmax(1)
expected = np.fromfile(assets / f"{kind}.expected", "<i2")
print(f"{kind}: {100 * (best == expected).mean():.1f} % of the symbols are the same; overflows: {overflows or 'none'}")
