#!/bin/sh
# Downloads the models (100 MB) from a release of this repository: they are too big for Git. A model that is there but is
# not the one of SHA256SUMS, such as that of an older version, is downloaded again.
set -e
cd "$(dirname "$0")/app/src/main/assets"
from=${1:-https://github.com/ghotriw/speech-align/releases/download/benchmark-models-2}
if command -v sha256sum >/dev/null; then sum="sha256sum"; else sum="shasum -a 256"; fi

# Models of earlier versions, which would only make the app bigger.
rm -f wav2vec2-fp32.onnx wav2vec2-int8.onnx wav2vec2-npu.onnx conformer-fp32.onnx
while read -r hash file; do
    [ ! -f "$file" ] || [ "$($sum "$file" | cut -d' ' -f1)" != "$hash" ] || continue
    curl -fL --retry 3 -o "$file.part" "$from/$file"
    mv "$file.part" "$file"
done <SHA256SUMS
$sum -c SHA256SUMS
