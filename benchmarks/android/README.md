# Android benchmark

Does the NPU of a phone run a speech model faster than its CPU? The app runs wav2vec2 and a small Conformer on both,
checks that the NPU hears the same as a computer does, and shows a page of text to share. It needs no network and no
permissions.

The NPU part works on **Snapdragon 888 and later** (Hexagon v68 to v81). On other chips the app measures the CPU only.

## Build

JDK 21 and the Android SDK. Gradle downloads the parts of the SDK it misses. `ANDROID_HOME` must point to the SDK.

```sh
git clone https://github.com/ghotriw/speech-align && cd speech-align/benchmarks/android && ./build.sh
```

The first run downloads the models, 600 MB. With one phone attached the script installs the app, which has 475 MB;
otherwise copy `app/build/outputs/apk/release/app-release.apk` to the phone and open it there.

The app needs about 1.5 GB of free space on the phone.

## Run

1. Close other apps. Unplug the charger and let the phone cool down if it is warm.
2. Open **NPU bench**, tap **Start**, and leave it open for about five minutes.
3. Tap **Share** or **Save file** and send the file, which has every measurement. The text on the screen is its summary.

Lines worth a look:

- `speed 40x`: a second of computing takes 40 s of sound. 5 s of the 7 s the model hears count, as in the real program.
- `ran on NPU`: all of the model. `QNN 90% ..., CPU 10% ...`: some of it. `THE NPU WAS NOT USED`: the reason follows.
- `same as computer 97%`: the share of moments with the same letter. Far below 90 % the NPU computes wrongly.
- `load 50 s, again 0.3 s`: the first time the model is compiled for the chip.

An error is a useful result too: please send it with everything below it.

## What is inside

- [ONNX Runtime](https://onnxruntime.ai) 1.29 with Qualcomm's QNN 2.42, from Maven. Its statistics are switched off.
- [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h), Apache-2.0, and
  [stt_en_conformer_ctc_small](https://huggingface.co/nvidia/stt_en_conformer_ctc_small), NVIDIA, CC-BY-4.0, both with
  inputs of a fixed size, and for the NPU without anything that is too long or too large for its 16-bit numbers.
  `tools/make_models.py` makes them.
- 7 s of a recording of [LibriSpeech](https://www.openslr.org/12), CC-BY-4.0.
