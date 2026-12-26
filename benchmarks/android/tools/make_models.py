# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "numpy",
#     "onnx==1.20.1",
#     "onnxruntime==1.24.3",
#     "torch==2.10.0",
#     "transformers==5.8.0",
# ]
# ///
"""Makes the files of app/src/main/assets: uv run tools/make_models.py CONFORMER_FOLDER

Nobody needs it to build the app when the assets are there. It needs in
CONFORMER_FOLDER the files model.onnx and model.int8.onnx of the Hugging Face repository
csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small.

An NPU wants inputs of one size: 7 s of sound here, of which the real program keeps 5 s.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import transformers.models.wav2vec2.modeling_wav2vec2 as wav2vec2
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).parents[3] / "tools"))
from conformer import COLUMNS, SAMPLES, example, features, fixed_conformer, simplify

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
fixed_conformer(conformer / "model.onnx", out / "conformer-npu.onnx")
(out / "conformer-int8.onnx").write_bytes((conformer / "model.int8.onnx").read_bytes())

sound = example()
even = ((sound - sound.mean()) / (sound.std() + 1e-5)).astype("<f4")
even.tofile(out / "wav2vec2.input")
spectrum = features(sound).astype("<f4")
spectrum.tofile(out / "conformer.input")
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
