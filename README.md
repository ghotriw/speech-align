# speech-align

Word-level forced alignment in Rust. It finds when each word of a known text is spoken in a recording, entirely on
device, on macOS, iOS and Android.

> **Early.** The alignment works and is measured. The interface will still change, and there are no Swift or Kotlin
> bindings yet.

```rust,no_run
use speech_align::{AlignOptions, Model, ModelOptions, align_file};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string("chapter.txt")?;
    let mut model = Model::load("models/conformer-ctc-small-int8.onnx", &ModelOptions::default())?;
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
curl -L --create-dirs -o models/conformer-ctc-small-int8.onnx https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small/resolve/808a1d9d688b060b008b4fb50817e0b1cb51e572/model.int8.onnx
cargo run --release --example align -- models/conformer-ctc-small-int8.onnx examples/recording.wav examples/recording.txt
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
letters and its time is a guess between its neighbours. The recording may also say things the text does not have, such as
an announcement, or have music.

## Models

The library does not contain a model. It knows two:

| | wav2vec2-base-960h | Conformer-CTC Small |
|---|---|---|
| Sizes | Core ML 180 MiB, ONNX 117 MiB | Core ML 26 MiB, ONNX 44 MiB |
| An hour of sound on an iPhone 14 Pro | 30 s with Core ML | **11 s** with Core ML, 36 s with ONNX |
| Better at | fewer small errors, over 0.1 s | fewer large errors at the start of a word, size, speed |
| How to get it | `uv run tools/export_coreml.py models`, then `xcrun coremlcompiler compile models/wav2vec2.mlpackage models`. For ONNX `uv run tools/export_model.py models` | For ONNX the download above, SHA-256 `66cfde4ce0b6da9e1a4352e58f0c968f87da23070cf229c81ae0d520cddad2a2`. For Core ML `uv run tools/export_conformer.py models`, then `xcrun coremlcompiler compile models/conformer.mlpackage models` |
| License | Apache-2.0 | CC-BY-4.0, NVIDIA |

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
- Single words that are not spoken are found less than half of the time. Longer passages are found nearly always.
- An hour of sound takes 6 MB of memory with wav2vec2 and 92 MB with the Conformer, besides the model. Give a book
  chapter by chapter.
- There is no way yet to see the progress or to cancel.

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

An app for iPhone that uses only Core ML does without ONNX Runtime:
`default-features = false, features = ["core-ml"]`.

[Symphonia](https://github.com/pdeljanov/Symphonia) reads the audio: MP3, AAC, ALAC, FLAC, Vorbis and WAV.

## How good and how fast

Conversational English with times made by hand, 25761 words of nine speakers, next to
[swift-forced-alignment](https://github.com/ghotriw/swift-forced-alignment) with Apple's speech recognizer:

| | Swift | wav2vec2 | Conformer |
|---|---:|---:|---:|
| Start of a word more than 0.2 s off | 8.7 % | 1.3 % | **0.4 %** |
| Start more than 0.5 s off | 1.8 % | 0.5 % | **0.1 %** |
| End more than 0.2 s off | 7.5 % | **1.1 %** | 2.7 % |
| End before a pause more than 0.2 s off | 20 % | **2 %** | 11 % |

A chapter of 56 minutes:

| | Time | Peak memory |
|---|---:|---:|
| iPhone 14 Pro, wav2vec2 with Core ML | 28 s | 87 MiB |
| iPhone 14 Pro, Conformer | 34 s | 219 MiB |
| Redmi 10C, Conformer | 230 s | 202 MiB |

[The measurements](benchmarks/README.md) tell the rest, and [benchmarks/android](benchmarks/android) is an app that finds
out what the NPU of an Android phone can do. If you have a recent one, its results are welcome.

## License

[Apache-2.0](LICENSE), but for the word pieces of the Conformer, which are NVIDIA's under
[CC-BY-4.0](LICENSES/CC-BY-4.0.txt). See [the third-party notices](THIRD_PARTY_NOTICES.md) for the models and libraries.
