"""Build the downloadable speech-align model and publish it on Hugging Face.

To publish a new version of a file, put it into .tmp/model-pack and its SHA-256 into SUMS.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".tmp/model-pack"
PACK = WORK / "conformer"
REPOSITORY = "ghotriw/speech-align-conformer-ctc-small-en"
REVISION = "50814cc873e91229b06d9028ddf2dfd61dfb66af"
ONNX = "conformer.onnx"
PACKAGE = "conformer.mlpackage.zip"
NPU = "conformer-npu.onnx"
URLS = {
    ONNX: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small/resolve/"
          "808a1d9d688b060b008b4fb50817e0b1cb51e572/model.int8.onnx",
    PACKAGE: f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{PACKAGE}",
    NPU: f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{NPU}",
}
SUMS = {
    ONNX: "66cfde4ce0b6da9e1a4352e58f0c968f87da23070cf229c81ae0d520cddad2a2",
    PACKAGE: "ddb824c86611dfccf2bd079d14ed64da3c275c7d96db770277b78ab6f3bfba9d",
    NPU: "5849e0a19b9abfe8067d3615c1e6b7042b5a57b5fda296be79d4a4a0f30e9429",
}
COMPILED = ("model.mil", "metadata.json", "coremldata.bin", "analytics/coremldata.bin", "weights/weight.bin")


def source(name):
    path = WORK / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SUMS[name]:
        part = WORK / (name + ".part")
        subprocess.run(["curl", "-fsSL", URLS[name], "-o", part], check=True)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SUMS[name]:
            raise SystemExit(f"SHA-256 mismatch for {name}")
        part.replace(path)
    return path


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    files = {name: source(name) for name in SUMS}
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        subprocess.run(["ditto", "-x", "-k", files[PACKAGE], temp], check=True)
        model, = Path(temp).rglob("*.mlpackage")
        subprocess.run(["xcrun", "coremlcompiler", "compile", model, temp], check=True)
        compiled = model.with_suffix(".mlmodelc").name
        out = Path(temp) / "pack"
        out.mkdir()
        for name, path in files.items():
            shutil.copyfile(path, out / name)
        shutil.copyfile(ROOT / "tools/model_card.md", out / "README.md")
        shutil.copyfile(ROOT / "LICENSES/CC-BY-4.0.txt", out / "LICENSE")
        for name in COMPILED:
            target = out / "conformer.mlmodelc" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(temp) / compiled / name, target)
        for path in out.rglob("*"):
            if path.is_file() and not path.stat().st_size:
                raise SystemExit(f"Empty file: {path}")
        if PACK.exists():
            shutil.rmtree(PACK)
        out.rename(PACK)
    print(PACK)


def publish():
    command = ["hf", "upload", REPOSITORY, str(PACK), ".", "--repo-type", "model", "--delete", "*"]
    output = subprocess.check_output(command, text=True)
    commits = re.findall(r"/commit/([0-9a-f]{40})", output)
    if not commits:
        raise SystemExit(f"Upload returned no commit ID: {output}")
    print(commits[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "publish"])
    args = parser.parse_args()
    build()
    if args.command == "publish":
        publish()
