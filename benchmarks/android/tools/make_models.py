# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "onnx==1.20.1", "onnxruntime==1.24.3"]
# ///
"""Makes the files of app/src/main/assets: uv run tools/make_models.py FOLDER

Nobody needs it to build the app when the assets are there. FOLDER has the files model.onnx and model.int8.onnx of the
Hugging Face repository csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parents[3] / "tools"))
from conformer import COLUMNS, example, features, fixed_conformer

source = Path(sys.argv[1])
out = Path(__file__).parent.parent / "app/src/main/assets"
fixed_conformer(source / "model.onnx", out / "conformer-npu.onnx")
(out / "conformer-int8.onnx").write_bytes((source / "model.int8.onnx").read_bytes())
spectrum = features(example()).astype("<f4")
spectrum.tofile(out / "conformer.input")

# What the models hear on a computer in full precision: the best symbol of every frame, a 16-bit number each.
inputs = {"audio_signal": spectrum[None], "length": np.array([COLUMNS])}
scores = []
for path in (source / "model.onnx", out / "conformer-npu.onnx"):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    scores.append(session.run(None, {value.name: inputs[value.name] for value in session.get_inputs()})[0][0])
best = [value.argmax(1) for value in scores]
print(f"for the NPU: {100 * (best[0] == best[1]).mean():.1f} % of the symbols are the same, largest difference of a",
      f"probability {np.abs(np.exp(scores[0]) - np.exp(scores[1])).max():.4f}")
best[0].astype("<i2").tofile(out / "conformer.expected")
