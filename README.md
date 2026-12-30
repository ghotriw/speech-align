# speech-align

Word-level forced alignment in Rust. It finds when each word of a known text is spoken in a recording, entirely on
device, on macOS, iOS and Android.

> **Early.** The alignment works and is measured. The interface will still change.

```rust,no_run
use speech_align::{AlignOptions, Model, ModelOptions, align_file};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string("chapter.txt")?;
    let mut model = Model::load("models/conformer.onnx", &ModelOptions::default())?;
    for word in align_file(&mut model, "chapter.mp3", &text, &AlignOptions::default())? {
        println!("{:.2} {:.2} {}", word.start, word.end, word.text);
    }
    Ok(())
}
```

## Try it

With Rust 1.92 or later, and a sentence from an audiobook that comes with the repository:

```sh
git clone https://github.com/ghotriw/speech-align && cd speech-align
curl -fL --create-dirs -o models/conformer.onnx https://huggingface.co/ghotriw/speech-align-conformer-ctc-small-en/resolve/50814cc873e91229b06d9028ddf2dfd61dfb66af/conformer.onnx
cargo run --release --example align -- models/conformer.onnx examples/recording.wav examples/recording.txt
```

It prints the start, end and score of every word:

```text
0.28  0.68  1.00  God
0.68  0.84  1.00  as
0.84  0.96  1.00  a
0.96  1.36  1.00  direct
1.36  2.08  1.00  consequence
2.08  2.20  1.00  of
...
```

Every word has a status: `Aligned`; `NotSpoken`, when the recording leaves it out; or `Estimated`, when it has no Latin
letters or digits and its time is a guess between its neighbours. Among words that are not spoken such a word is
`NotSpoken` too, though the model cannot tell: its `is_readable` is false, so leave it out when you count how much of the
text was found. The recording may also say things the text does not have, such as an announcement, or have music.

## Model

The library runs [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) by NVIDIA, under
CC-BY-4.0, and does not contain it. An app that ships the model has to name NVIDIA.

| | Size | How to get it |
|---|---|---|
| Core ML, for iOS 18, macOS 15 and later | 26 MiB | [`conformer.mlpackage.zip`](https://huggingface.co/ghotriw/speech-align-conformer-ctc-small-en/resolve/50814cc873e91229b06d9028ddf2dfd61dfb66af/conformer.mlpackage.zip), SHA-256 `ddb824c86611dfccf2bd079d14ed64da3c275c7d96db770277b78ab6f3bfba9d`. Xcode compiles it into your app; for the command line `xcrun coremlcompiler compile conformer-ctc-small-en.mlpackage models`. `tools/export_conformer.py` makes it |
| ONNX, for Android and any CPU | 44 MiB | [`conformer.onnx`](https://huggingface.co/ghotriw/speech-align-conformer-ctc-small-en/resolve/50814cc873e91229b06d9028ddf2dfd61dfb66af/conformer.onnx), SHA-256 `66cfde4ce0b6da9e1a4352e58f0c968f87da23070cf229c81ae0d520cddad2a2`. It is `model.int8.onnx` of [sherpa-onnx](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small), unchanged |

Both give the same times. For on-device downloads, the
[Hugging Face model repository](https://huggingface.co/ghotriw/speech-align-conformer-ctc-small-en)
provides compiled `conformer.mlmodelc/` and `conformer.onnx`. On a Mac with Xcode,
`python3 tools/model_pack.py build` prepares all the formats in `.tmp/model-pack/conformer`.
The `publish` command rebuilds the pack and uploads it with the Hugging Face CLI (`hf`).

## Platforms

| | ONNX Runtime | Core ML |
|---|---|---|
| macOS, Apple silicon | Measured | Measured |
| iOS, arm64 | Measured | Measured |
| Android, arm64 | Measured | |
| Linux | The tests, one with a model | |
| Windows | Not tried | |

## Limits

- English only, and the text has to be known: it does not transcribe.
- Of single words that are not spoken only a fifth is found, of passages of five words 93 %, and longer ones nearly
  always. The others get a time next to their neighbours.
- An hour of sound takes 93 MB of memory besides the model. Give a book chapter by chapter.
- To show the progress or to cancel, wrap the blocks of sound that `Model::emissions` takes: count them, or give an error.
  Only the alignment after it, half a second for an hour of sound on an iPhone, cannot be stopped.
- AAC in a file without a container (`.aac`) comes out about 0.02 to 0.05 s late: it does not say how much silence the
  encoder has put first. A part of an MP3 file that is damaged beyond recognition is left out, and what follows is early.

## Installation

Not on crates.io yet:

```toml
[dependencies]
speech-align = { git = "https://github.com/ghotriw/speech-align" }
```

| Feature | |
|---|---|
| `onnx` (default) | ONNX Runtime, which the [`ort`](https://ort.pyke.io) crate downloads when it builds |
| `core-ml` (default) | Core ML. It does nothing on other systems than Apple's |
| `onnx-dynamic` | `onnx`, with an ONNX Runtime that your app brings along: `ORT_DYLIB_PATH` says where it is |

Only an app should turn on `onnx-dynamic`, not a library: Cargo joins the features of all dependencies, so it changes how
every crate in the app loads ONNX Runtime.

An app for iPhone that uses only Core ML does without ONNX Runtime:
`default-features = false, features = ["core-ml"]`.

[Symphonia](https://github.com/pdeljanov/Symphonia) reads the audio: MP3, AAC, ALAC, FLAC, Vorbis and WAV.

## How good and how fast

Conversational English, 25761 words of nine speakers who were not used to tune anything, against times made by hand. Half
of the words start within 0.03 s of them.

| Further off than | 0.1 s | 0.2 s | 0.5 s |
|---|---:|---:|---:|
| Start of a word | 5.7 % | 0.4 % | 0.1 % |
| End of a word | 6.4 % | 2.0 % | 0.2 % |
| End before a pause | 11.9 % | 5.5 % | 1.3 % |

A chapter of 56 minutes:

| | Time | Peak memory |
|---|---:|---:|
| iPhone 14 Pro, Core ML | 10 s | 103 MiB |
| iPhone 14 Pro, ONNX | 33 s | 219 MiB |
| Redmi 10C, a slow phone with Android | 230 s | 202 MiB |

[The measurements](benchmarks/README.md) tell the rest, and [benchmarks/android](benchmarks/android) is an app that finds
out what the NPU of an Android phone can do. If you have a recent one, its results are welcome.

## License

[Apache-2.0](LICENSE), but for the word pieces of the model, which are NVIDIA's under
[CC-BY-4.0](LICENSES/CC-BY-4.0.txt). See [the third-party notices](THIRD_PARTY_NOTICES.md) for the models and libraries.
