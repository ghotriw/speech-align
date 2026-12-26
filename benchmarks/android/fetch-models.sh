#!/bin/sh
# Downloads the models (600 MB) from a release of this repository: they are too big for Git.
set -e
cd "$(dirname "$0")/app/src/main/assets"
from=${1:-https://github.com/ghotriw/speech-align/releases/download/benchmark-models-1}
for name in wav2vec2-fp32 wav2vec2-int8 conformer-fp32 conformer-int8; do
    [ -f "$name.onnx" ] || { curl -fL --retry 3 -o "$name.part" "$from/$name.onnx" && mv "$name.part" "$name.onnx"; }
done
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
