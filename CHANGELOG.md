# Changelog

The format is that of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org); before 1.0 a minor version may change the interface.

## Unreleased

The first version.

- Finds the start and end of every word of an English text in a recording, and the words the recording leaves out.
- Finds ends before pauses by the loudness of the sound.
- Runs Conformer-CTC Small with ONNX Runtime or Core ML.
- Reads MP3, AAC, ALAC, FLAC, Vorbis and WAV, without the silence that encoders of AAC put first.
