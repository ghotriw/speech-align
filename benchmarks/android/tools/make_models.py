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
    def __init__(self):
        super().__init__()
        self.m = wav2vec2.Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h", attn_implementation="eager")

    def forward(self, x):
        return self.m(x).logits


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
with torch.no_grad():
    torch.onnx.export(Scores().eval(), torch.randn(1, SAMPLES), str(full), input_names=["x"], output_names=["y"],
                      opset_version=20, dynamo=False)
simplify(full, out / "wav2vec2-fp32.onnx")
quantize_dynamic(out / "wav2vec2-fp32.onnx", out / "wav2vec2-int8.onnx", weight_type=QuantType.QInt8,
                 op_types_to_quantize=["MatMul"], per_channel=True)
full.unlink()
session = ort.InferenceSession(str(conformer / "model.onnx"))
sizes = {name: size for value in session.get_inputs() for name, size in zip(value.shape, (1, 80, COLUMNS))
         if isinstance(name, str)}
simplify(conformer / "model.onnx", out / "conformer-fp32.onnx", sizes)
(out / "conformer-int8.onnx").write_bytes((conformer / "model.int8.onnx").read_bytes())

sound = wavfile.read(conformer / "test_wavs/1.wav")[1][:SAMPLES].astype(np.float32) / 32768
even = ((sound - sound.mean()) / (sound.std() + 1e-5)).astype("<f4")
even.tofile(out / "wav2vec2.input")
features(sound).astype("<f4").tofile(out / "conformer.input")
# What the models hear on a computer in full precision: the best symbol of every frame, a 16-bit number each.
for name in ("wav2vec2", "conformer"):
    session = ort.InferenceSession(str(out / f"{name}-fp32.onnx"), providers=["CPUExecutionProvider"])
    data = np.fromfile(out / f"{name}.input", "<f4")
    inputs = {"x": data[None]} if name == "wav2vec2" else {
        "audio_signal": data.reshape(1, 80, COLUMNS), "length": np.array([COLUMNS])}
    best = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0][0].argmax(1)
    best.astype("<i2").tofile(out / f"{name}.expected")
