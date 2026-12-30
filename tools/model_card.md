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
of a known English text is spoken in a recording. Download the compiled Core ML directory for
Apple devices or the ONNX file for CPU inference.

This is [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small)
by **NVIDIA**. It is not an official NVIDIA release.

## Origin

- Core ML: `conformer-ctc-small-en.mlpackage` of the
  [release models-1](https://github.com/ghotriw/speech-align/releases/tag/models-1) of speech-align.
- ONNX: `conformer-ctc-small-en-int8.onnx` of the same release, which is `model.int8.onnx` of
  [csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small).

## Changes

- `conformer.mlmodelc` was converted to Core ML with `tools/export_conformer.py` of speech-align and
  compiled with `coremlcompiler`.
- `conformer.onnx` is an export with 8-bit weights, unchanged but for its name.

## Layout

- `conformer.mlmodelc`: for iPhone, iPad and Mac.
- `conformer.onnx`: for Android and other CPU targets.

## License

NVIDIA released the model under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These files
are shared under the same license. The text is in [LICENSE](LICENSE).
