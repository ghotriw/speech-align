# Third-party notices

The code of this repository is licensed under the [Apache License 2.0](LICENSE). This file lists the work of others that
it contains, links or uses, where the license asks for more than keeping a copyright line.

| Component | Where | License |
| --- | --- | --- |
| The word pieces of [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small) by NVIDIA | `src/conformer_pieces.tsv`, written out as text with their scores | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| The model itself | Downloaded by you. An app that ships it has to name NVIDIA | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) by Meta | Downloaded and converted by you | [Apache-2.0](LICENSE) |
| [Symphonia](https://github.com/pdeljanov/Symphonia), which decodes the audio | Linked, unchanged | [MPL-2.0](LICENSES/MPL-2.0.txt) |
| A sentence of [LibriSpeech](https://www.openslr.org/12) by Vassil Panayotov and others, read for LibriVox | `examples/recording.wav`, unchanged | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) by Microsoft | Linked, unchanged | MIT |

The other Rust dependencies have permissive licenses; `cargo tree --format "{p} {l}"` lists them.

`benchmarks/android` is an app of its own. It also uses Qualcomm's QNN runtime, under Qualcomm's license, which Gradle
downloads when you build it, and contains seven seconds of the recording above.
