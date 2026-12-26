# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "coremltools==9.0",
#     "numpy==2.3.5",
#     "onnx==1.20.1",
#     "onnxruntime==1.24.3",
#     "torch==2.7.0",
# ]
# ///
"""Makes models/conformer-ctc-small-en.mlpackage for the Neural Engine: uv run tools/export_conformer.py models

Without uv install the packages listed above. It downloads the ONNX model (85 MB), which is NVIDIA's
stt_en_conformer_ctc_small under CC-BY-4.0, and runs its graph in PyTorch, because coremltools does not read ONNX. The
input is a spectrum of 7 s, 80 x 700, and the output the scores of 1025 symbols in 175 frames, before the softmax.
"""
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

import coremltools as ct
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import numpy_helper

from conformer import COLUMNS, example, features, fixed_conformer

MODEL = ("https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small/resolve/"
         "808a1d9d688b060b008b4fb50817e0b1cb51e572/model.onnx")
SHA256 = "441328b21c76594232602e7bb10aad195809502093b39b16ebeba06ef86e0b17"


def integers(tensor):
    return [int(value) for value in tensor.reshape(-1).tolist()]


def reshape(x, shape):
    # int: while PyTorch traces, sizes are tensors, and Core ML would compute them.
    return x.reshape([int(x.shape[at]) if size == 0 else size for at, size in enumerate(integers(shape))])


def convolution(x, weight, bias=None, *, kernel_shape, pads=None, strides=None, dilations=None, group=1, **rest):
    size = len(kernel_shape)
    pads = pads or [0] * 2 * size
    assert pads[:size] == pads[size:] and rest.get("auto_pad", b"NOTSET") == b"NOTSET"
    run = F.conv2d if size == 2 else F.conv1d
    return run(x, weight, bias, strides or [1] * size, pads[:size], dilations or [1] * size, group)


def linear(x, weight, bias=None, *, transB=0, **rest):
    assert not rest.get("transA") and rest.get("alpha", 1) == 1 and rest.get("beta", 1) == 1
    return F.linear(x, (weight if transB else weight.t()).contiguous(), bias)


def pad(x, pads, *rest, **attributes):
    pads = integers(pads)
    size = len(pads) // 2
    pairs = [pads[axis + side] for axis in reversed(range(size)) for side in (0, size)]
    while len(pairs) > 2 and pairs[-2:] == [0, 0]:
        pairs = pairs[:-2]
    return F.pad(x, pairs)


def cut(x, starts, ends, axes=None, steps=None):
    assert steps is None or set(integers(steps)) == {1}
    axes = integers(axes) if axes is not None else range(len(starts))
    for axis, start, end in zip(axes, integers(starts), integers(ends)):
        size = int(x.shape[axis])
        start, end = (min(place + size if place < 0 else place, size) for place in (start, end))
        x = x.narrow(axis, start, end - start)
    return x


def unsqueeze(x, axes):
    for axis in sorted(integers(axes)):
        x = x.unsqueeze(axis)
    return x


# Only what this model has.
OPERATIONS = {
    "Add": lambda a, b: a + b,
    "And": lambda a, b: a & b,
    "Cast": lambda x, to: x.to({1: torch.float32, 6: torch.int32, 7: torch.int64, 9: torch.bool}[to]),
    "Conv": convolution,
    "Div": lambda a, b: a / b if a.is_floating_point() else torch.div(a, b, rounding_mode="trunc"),
    "Floor": torch.floor,
    "Gemm": linear,
    "LayerNormalization": lambda x, scale, bias, axis, epsilon, **_: F.layer_norm(x, scale.shape, scale, bias, epsilon),
    "Less": lambda a, b: a < b,
    "MatMul": torch.matmul,
    "Mul": lambda a, b: a * b,
    "Not": lambda x: ~x,
    "Pad": pad,
    "Relu": F.relu,
    "Reshape": lambda x, shape, **_: reshape(x, shape),
    "Sigmoid": torch.sigmoid,
    "Slice": cut,
    "Softmax": lambda x, axis: torch.softmax(x, axis),
    "Tile": lambda x, times: x.repeat(integers(times)),
    "Transpose": lambda x, perm: x.permute(perm),
    "Unsqueeze": unsqueeze,
    "Where": torch.where,
}


class Graph(torch.nn.Module):
    """The operations that depend on the sound. The others give the same every time, as the size is fixed."""

    def __init__(self, graph):
        super().__init__()
        self.values = {tensor.name: torch.from_numpy(numpy_helper.to_array(tensor).copy()) for tensor in graph.initializer}
        self.values["length"] = torch.tensor([COLUMNS])
        self.steps = []
        for node in graph.node:
            names = [name for name in node.input if name]
            if node.op_type == "LogSoftmax":
                self.output = names[0]  # the library makes probabilities of the scores, with 32 bits
                continue
            attributes = {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}
            if node.op_type == "Split":
                parts, axis = len(node.output), attributes["axis"]
                step = lambda x, *_, parts=parts, axis=axis: torch.chunk(x, parts, axis)
            else:
                step = lambda *x, run=OPERATIONS[node.op_type], attributes=attributes: (run(*x, **attributes),)
            if all(name in self.values for name in names):
                self.values.update(zip(node.output, step(*(self.values[name] for name in names))))
            elif node.op_type == "Where" and names[0] in self.values and not self.values[names[0]].any():
                # The mask of sounds that do not fill the input.
                self.steps.append((lambda x: (x,), names[2:], node.output))
            else:
                self.steps.append((step, names, node.output))

    def forward(self, x):
        values = {"audio_signal": x}
        for step, names, outputs in self.steps:
            values.update(zip(outputs, step(*(values[name] if name in values else self.values[name] for name in names))))
        return values[self.output]


out = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as folder:
    source, fixed = Path(folder) / "model.onnx", Path(folder) / "fixed.onnx"
    urllib.request.urlretrieve(MODEL, source)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA256, "another file than expected"
    fixed_conformer(source, fixed)
    model = onnx.load(fixed)
    spectrum = features(example())[None]
    inputs = {"audio_signal": spectrum, "length": np.array([COLUMNS])}
    session = ort.InferenceSession(str(fixed), providers=["CPUExecutionProvider"])
    expected = session.run(None, {value.name: inputs[value.name] for value in session.get_inputs()})[0][0].argmax(1)

graph = Graph(model.graph).eval()
with torch.no_grad():
    assert (graph(torch.from_numpy(spectrum))[0].argmax(1).numpy() == expected).all(), "PyTorch hears something else"
    traced = torch.jit.trace(graph, torch.from_numpy(spectrum), check_trace=False)
package = ct.convert(
    traced,
    inputs=[ct.TensorType(name="x", shape=spectrum.shape, dtype=np.float32)],
    outputs=[ct.TensorType(name="y", dtype=np.float32)],
    minimum_deployment_target=ct.target.iOS18,
    compute_precision=ct.precision.FLOAT16,
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)
package.author = "NVIDIA"
package.license = "CC-BY-4.0"
package.short_description = "stt_en_conformer_ctc_small, converted by speech-align"
heard = package.predict({"x": spectrum})["y"][0].argmax(1)
print(f"{100 * (heard == expected).mean():.1f} % of the symbols are those of the ONNX model")
package.save(str(out / "conformer-ctc-small-en.mlpackage"))
