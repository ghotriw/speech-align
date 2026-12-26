# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "numpy",
#     "onnx==1.20.1",
#     "onnxruntime==1.24.3",
#     "torch==2.10.0",
#     "transformers==5.8.0",
#     "scipy==1.16.3",
# ]
# ///
"""Makes the files of app/src/main/assets: uv run tools/make_models.py CONFORMER_FOLDER

Nobody needs it to build the app when the assets are there. It needs in
CONFORMER_FOLDER the files model.onnx, model.int8.onnx and test_wavs/1.wav of the Hugging Face repository
csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small.

An NPU wants inputs of one size: 7 s of sound here, of which the real program keeps 5 s.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import transformers.models.wav2vec2.modeling_wav2vec2 as wav2vec2
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.io import wavfile

SAMPLES = 112_000
COLUMNS = SAMPLES // 160
out = Path(__file__).parent.parent / "app/src/main/assets"
conformer = Path(sys.argv[1])
wav2vec2.create_bidirectional_mask = lambda *args, **kwargs: None  # every sound fills its input


class Scores(torch.nn.Module):
    def __init__(self, npu=False):
        super().__init__()
        self.m = wav2vec2.Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h", attn_implementation="eager")
        if npu:
            for_npu(self.m)

    def forward(self, x):
        return self.m(x).logits


class Sliced(torch.nn.Module):
    """A convolution over a long sound, in slices that overlap: the NPU has little memory of its own. The result is the
    same. The idea is Qualcomm's, for WavLM in quic/ai-hub-models."""

    def __init__(self, conv, size):
        super().__init__()
        self.conv, self.size, self.overlap = conv, size, conv.kernel_size[0] - conv.stride[0]

    def forward(self, x):
        length = x.shape[-1]
        starts = [start for start in range(0, length, self.size) if length - start >= self.conv.kernel_size[0]]
        return torch.cat([self.conv(x[:, :, start : start + self.size + self.overlap]) for start in starts], -1)


class First(torch.nn.Module):
    """The first convolution, 10 samples wide in steps of 5, as one over 5 x 22400, and its norm over two rows."""

    def __init__(self, layer):
        super().__init__()
        old = layer.conv
        self.conv = torch.nn.Conv2d(1, old.out_channels, (5, 2), bias=False)
        self.conv.weight.data = old.weight.data.view(-1, 1, 2, 5).permute(0, 1, 3, 2).clone()
        self.norm, self.activation = layer.layer_norm, layer.activation

    def forward(self, x):
        x = x.view(1, 1, SAMPLES // 5, 5).permute(0, 1, 3, 2)
        half = SAMPLES // 10
        first, second = self.conv(x[..., : half + 1]), self.conv(x[..., half:])
        # The second row lacks one of 11200 places; its last one is said twice, which hardly changes the norm.
        x = self.activation(self.norm(torch.cat([first, torch.cat([second, second[..., -1:]], -1)], 2)))
        return torch.cat([x[:, :, 0], x[:, :, 1, :-1]], -1)


def attention(module, query, key, value, mask, scaling=None, **rest):
    """The attention of Transformers, scaled before the product and not after it: the product reaches 149000, and the 16-bit
    numbers of an NPU end at 65504."""
    weights = torch.matmul(query * query.size(-1) ** -0.5, key.transpose(2, 3)).softmax(-1)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


def for_npu(model):
    """wav2vec2 with nothing in it that is too long for an NPU. `attention` keeps the numbers small."""
    layers = model.wav2vec2.feature_extractor.conv_layers
    layers[0] = First(layers[0])
    for index in range(1, 7):
        layers[index].conv = Sliced(layers[index].conv, 8000 if index == 1 else 4000)
    return model


def one_step_norms(path, inputs):
    """Puts one operation for the eight that make up every layer norm of the Conformer. An NPU counts with 16 bits, which
    end at 65504, and the squares inside reach 460 million. The norm does not change when its input is scaled, so large
    inputs are made small first.

    Epsilon is not scaled along, as it should be to the letter: 1e-5 / 512² is zero in 16 bits, and then nothing guards
    the division. It changes the norms by 0.005 % at most, measured with speech, noise and silence."""
    model = onnx.load(path)
    graph = model.graph
    maker = {name: node for node in graph.node for name in node.output}
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    squares = [node for node in graph.node if node.op_type == "Pow"]
    centred = [square.input[0] for square in squares]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in centred)
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    largest = [float(np.abs(value).max()) for value in session.run(centred, inputs)]
    scaled = 0
    for square, large in zip(squares, largest):
        minus = maker[square.input[0]]
        (mean,) = users[square.output[0]]
        (plus,) = users[mean.output[0]]
        (root,) = users[plus.output[0]]
        (divide,) = users[root.output[0]]
        (weight,) = users[divide.output[0]]
        (bias,) = users[weight.output[0]]
        assert [node.op_type for node in (minus, mean, plus, root, divide, weight, bias)] == [
            "Sub", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"]
        source = minus.input[0]
        constant = lambda node, other: next(name for name in node.input if name != other)
        new = []
        if large > 100:
            scale = f"scale{scaled}"
            graph.initializer.append(onnx.numpy_helper.from_array(np.float32(2.0 ** -np.ceil(np.log2(large / 50))), scale))
            new.append(onnx.helper.make_node("Mul", [source, scale], [scale + "d"]))
            source, scaled = scale + "d", scaled + 1
        new.append(onnx.helper.make_node("LayerNormalization", [
            source, constant(weight, divide.output[0]), constant(bias, weight.output[0])], bias.output, axis=-1, epsilon=1e-5))
        place = list(graph.node).index(bias)
        for node in reversed(new):
            graph.node.insert(place, node)
        for node in (maker[minus.input[1]], minus, square, mean, plus, root, divide, weight, bias):
            graph.node.remove(node)
    model.opset_import[0].version = 17
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(len(squares), "norms,", scaled, "of them scaled")


def simplify(source, target, sizes={}):
    """Fixed sizes, and everything computed that follows from them. Only standard operations are left."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    for name, size in sizes.items():
        options.add_free_dimension_override_by_name(name, size)
    ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    # ONNX Runtime will optimize the file again and make the same names: give these others.
    model = onnx.load(target)
    names = {tensor.name: f"w{index}" for index, tensor in enumerate(model.graph.initializer)}
    for tensor in model.graph.initializer:
        tensor.name = names[tensor.name]
    for node in model.graph.node:
        node.input[:] = [names.get(name, name) for name in node.input]
    del model.graph.value_info[:]
    used = {node.domain for node in model.graph.node}
    kept = [domain for domain in model.opset_import if domain.domain in used]
    del model.opset_import[:]
    model.opset_import.extend(kept)
    onnx.save(model, target)


def features(sound, bands=80):
    """The log mel spectrum of NVIDIA NeMo."""
    step = np.log(6.4) / 27
    hertz = lambda mel: np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * step))
    edges = hertz(np.linspace(0, 15 + np.log(8) / step, bands + 2))
    rise = edges[:, None] - np.linspace(0, 8000, 257)
    width = np.diff(edges)
    bank = np.maximum(0, np.minimum(-rise[:-2] / width[:-1, None], rise[2:] / width[1:, None]))
    bank *= (2 / (edges[2:] - edges[:-2]))[:, None]
    window = np.zeros(512)
    window[56:456] = np.hanning(400)
    sound = sound * 0.1 / np.sqrt((sound**2).mean())
    sound = np.pad(np.concatenate([sound[:1], sound[1:] - 0.97 * sound[:-1]]), 256)
    pieces = np.lib.stride_tricks.sliding_window_view(sound, 512)[::160] * window
    result = np.log((np.abs(np.fft.rfft(pieces)) ** 2) @ bank.T + 2**-24)[:COLUMNS]
    return ((result - result.mean(0)) / (result.std(0, ddof=1) + 1e-5)).T.astype(np.float32)


full = out / "full.tmp"
original, wav2vec2.eager_attention_forward = wav2vec2.eager_attention_forward, attention
with torch.no_grad():
    torch.onnx.export(Scores(npu=True).eval(), torch.randn(1, SAMPLES), str(full), input_names=["x"], output_names=["y"],
                      opset_version=20, dynamo=False)
# The model for the CPU, and what the one for the NPU is compared with, are as Transformers has them.
wav2vec2.eager_attention_forward = original
simplify(full, out / "wav2vec2-npu.onnx")
with torch.no_grad():
    torch.onnx.export(Scores().eval(), torch.randn(1, SAMPLES), str(full), input_names=["x"], output_names=["y"],
                      opset_version=20, dynamo=False)
quantize_dynamic(full, out / "wav2vec2-int8.onnx", weight_type=QuantType.QInt8,
                 op_types_to_quantize=["MatMul"], per_channel=True)
session = ort.InferenceSession(str(conformer / "model.onnx"))
sizes = {name: size for value in session.get_inputs() for name, size in zip(value.shape, (1, 80, COLUMNS))
         if isinstance(name, str)}
simplify(conformer / "model.onnx", out / "conformer-npu.onnx", sizes)
(out / "conformer-int8.onnx").write_bytes((conformer / "model.int8.onnx").read_bytes())

sound = wavfile.read(conformer / "test_wavs/1.wav")[1][:SAMPLES].astype(np.float32) / 32768
even = ((sound - sound.mean()) / (sound.std() + 1e-5)).astype("<f4")
even.tofile(out / "wav2vec2.input")
spectrum = features(sound).astype("<f4")
spectrum.tofile(out / "conformer.input")
one_step_norms(out / "conformer-npu.onnx", {"audio_signal": spectrum[None], "length": np.array([COLUMNS])})
# What the models hear on a computer in full precision: the best symbol of every frame, a 16-bit number each.
originals = {"wav2vec2": full, "conformer": conformer / "model.onnx"}
for name, source in originals.items():
    data = np.fromfile(out / f"{name}.input", "<f4")
    inputs = {"x": data[None]} if name == "wav2vec2" else {
        "audio_signal": data.reshape(1, 80, COLUMNS), "length": np.array([COLUMNS])}
    scores = []
    for path in (source, out / f"{name}-npu.onnx"):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        value = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0][0]
        scores.append(value - np.logaddexp.reduce(value, axis=-1, keepdims=True))
    best = [value.argmax(1) for value in scores]
    print(name, "for the NPU: same symbols", f"{100 * (best[0] == best[1]).mean():.1f} %, largest difference of a probability",
          f"{np.abs(np.exp(scores[0]) - np.exp(scores[1])).max():.4f}")
    best[0].astype("<i2").tofile(out / f"{name}.expected")
full.unlink()
