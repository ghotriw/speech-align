# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "onnx==1.20.1",
#     "onnxruntime==1.24.3",
#     "torch==2.10.0",
#     "transformers==5.8.0",
# ]
# ///
"""Makes models/wav2vec2-base-960h-int8.onnx: uv run tools/export_model.py models

Downloads facebook/wav2vec2-base-960h (Apache-2.0) on the first run. Without uv install the packages listed above.
The library itself needs no Python.
"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers.models.wav2vec2.modeling_wav2vec2 as wav2vec2
from onnxruntime.quantization import QuantType, quantize_dynamic

NAME = "wav2vec2-base-960h"

# Every sound fills its input, so no attention mask is needed; the exporter fails on the code that makes one.
wav2vec2.create_bidirectional_mask = lambda *args, **kwargs: None


class LogProbabilities(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = wav2vec2.Wav2Vec2ForCTC.from_pretrained(f"facebook/{NAME}", attn_implementation="eager").eval()

    def forward(self, x):
        return torch.log_softmax(self.m(x).logits, -1)


out = Path(sys.argv[1]) / f"{NAME}-int8.onnx"
with TemporaryDirectory() as folder:
    full = Path(folder) / "fp32.onnx"
    torch.onnx.export(
        LogProbabilities(),
        torch.randn(1, 16000 * 7),
        str(full),
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {1: "samples"}, "y": {1: "frames"}},
        opset_version=17,
        dynamo=False,
    )
    # Only the matrices: quantized convolutions are slow.
    quantize_dynamic(full, out, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True)
print(out, out.stat().st_size // 2**20, "MiB")
