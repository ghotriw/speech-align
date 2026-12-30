"""Build the downloadable speech-align model from the models-1 release."""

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
RELEASE = "https://github.com/ghotriw/speech-align/releases/download/models-1/"
ONNX = "conformer-ctc-small-en-int8.onnx"
PACKAGE = "conformer-ctc-small-en.mlpackage.zip"
SUMS = {
    ONNX: "66cfde4ce0b6da9e1a4352e58f0c968f87da23070cf229c81ae0d520cddad2a2",
    PACKAGE: "ddb824c86611dfccf2bd079d14ed64da3c275c7d96db770277b78ab6f3bfba9d",
}
COMPILED = ("model.mil", "metadata.json", "coremldata.bin", "analytics/coremldata.bin", "weights/weight.bin")


def source(name):
    path = WORK / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SUMS[name]:
        part = WORK / (name + ".part")
        subprocess.run(["curl", "-fsSL", RELEASE + name, "-o", part], check=True)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SUMS[name]:
            raise SystemExit(f"SHA-256 mismatch for {name}")
        part.replace(path)
    return path


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    onnx, package = source(ONNX), source(PACKAGE)
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        subprocess.run(["ditto", "-x", "-k", package, temp], check=True)
        model, = Path(temp).rglob("*.mlpackage")
        subprocess.run(["xcrun", "coremlcompiler", "compile", model, temp], check=True)
        compiled = model.with_suffix(".mlmodelc").name
        out = Path(temp) / "pack"
        out.mkdir()
        shutil.copyfile(onnx, out / "conformer.onnx")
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
