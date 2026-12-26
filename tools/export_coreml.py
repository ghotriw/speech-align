# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "coremltools==9.0",
#     "numpy",
#     "torch==2.7.0",
#     "transformers==4.57.6",
# ]
# ///
"""Makes models/wav2vec2.mlpackage for the Neural Engine: uv run tools/export_coreml.py models

Without uv install the packages listed above. PyTorch 2.7 is the newest that coremltools 9 was tested with, and 2.16
has no torch.jit.trace.

The input has a fixed size, 7 s, or the Neural Engine is not used. The output is not normalized: in FP16 a softmax
followed by a logarithm loses small probabilities, so the caller does it in FP32.
"""
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import transformers.models.wav2vec2.modeling_wav2vec2 as wav2vec2

SAMPLES = 112_000

# Every sound fills its input, so no attention mask is needed.
wav2vec2.create_bidirectional_mask = lambda *args, **kwargs: None


class Scores(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = wav2vec2.Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h", attn_implementation="eager")

    def forward(self, x):
        return self.m(x).logits


with torch.no_grad():
    traced = torch.jit.trace(Scores().eval(), torch.randn(1, SAMPLES), check_trace=False)
model = ct.convert(
    traced,
    inputs=[ct.TensorType(name="x", shape=(1, SAMPLES), dtype=np.float32)],
    outputs=[ct.TensorType(name="y", dtype=np.float32)],
    minimum_deployment_target=ct.target.iOS18,
    compute_precision=ct.precision.FLOAT16,
)
model.save(str(Path(sys.argv[1]) / "wav2vec2.mlpackage"))
