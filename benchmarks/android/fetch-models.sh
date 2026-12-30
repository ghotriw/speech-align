#!/bin/sh
# Downloads the models (100 MB) from Hugging Face: they are too big for Git. A model that is there but is
# not the one of SHA256SUMS, such as that of an older version, is downloaded again.
set -e
cd "$(dirname "$0")/app/src/main/assets"
from=${1:-https://huggingface.co/ghotriw/speech-align-conformer-ctc-small-en/resolve/50814cc873e91229b06d9028ddf2dfd61dfb66af}
if command -v sha256sum >/dev/null; then sum="sha256sum"; else sum="shasum -a 256"; fi

while read -r hash file; do
    [ ! -f "$file" ] || [ "$($sum "$file" | cut -d' ' -f1)" != "$hash" ] || continue
    curl -fL --retry 3 -o "$file.part" "$from/$file"
    mv "$file.part" "$file"
done <SHA256SUMS
$sum -c SHA256SUMS
