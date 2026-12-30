---
license: cc-by-4.0
base_model: nvidia/stt_en_conformer_ctc_small
pipeline_tag: automatic-speech-recognition
language:
  - en
tags:
  - coreml
  - onnx
  - forced-alignment
---

# English Conformer CTC Small for speech-align

[speech-align](https://github.com/ghotriw/speech-align) uses these models to find when each word
of a known English text is spoken in a recording. Download only the format you need.

This is [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small)
by **NVIDIA**. It is not an official NVIDIA release.

## Origin

- Core ML: `model.onnx` of the sherpa-onnx repository below, converted by speech-align.
- ONNX for the NPU: `model.onnx` of the same repository, changed by speech-align.
- ONNX: `model.int8.onnx` of
  [csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small).

## Changes

- `conformer.mlpackage.zip` was converted to Core ML with `tools/export_conformer.py` of speech-align.
- `conformer.mlmodelc` is the same model, compiled with `coremlcompiler`.
- `conformer.onnx` is an export with 8-bit weights, unchanged but for its name.
- `conformer-npu.onnx` has an input of a fixed size and numbers that fit 16 bits. It was made with
  `benchmarks/android/tools/make_models.py` of speech-align.

## Layout

- `conformer.mlmodelc`: compiled, for apps that download the model on iPhone, iPad and Mac.
- `conformer.mlpackage.zip`: for developers; Xcode compiles it into the app.
- `conformer.onnx`: for Android and other CPU targets.
- `conformer-npu.onnx`: for the NPU of Snapdragon. Only the Android benchmark of speech-align uses it so far.

## License

NVIDIA released the model under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These files
are shared under the same license. The text is in [LICENSE](LICENSE).
