# Measurements

Made on 26 December 2026. The [Buckeye Corpus](https://buckeyecorpus.osu.edu) has conversational American English with
times of words corrected by hand. Its license forbids passing it on, so neither the audio nor the text is here. The
corrections and costs were chosen on speakers 1 to 8 and checked on speakers 9 to 17.

| Folder | What it measures |
|---|---|
| `accuracy` | `buckeye`: starts and ends of words. `mismatch`: text and recording that differ, from what `emissions` saved |
| `phones` | Time and memory on an iPhone and on Android |
| `android` | An app for others: what the NPU of a phone can do |
| `swift` | swift-forced-alignment on the same recordings |

```sh
cargo run --release -p accuracy --bin buckeye -- models/conformer-ctc-small-int8.onnx CORPUS/s0901b CORPUS/s1001b
```

## Against swift-forced-alignment

26 December 2026. The same 18 whole recordings of the Buckeye Corpus, speakers 9 to 17, 25761 words, with times made by
hand. The Swift package runs with eSpeak-NG and `AppleRecognizer`. A word taken as not said counts as an error.

| | Swift | wav2vec2, Core ML | Conformer |
|---|---:|---:|---:|
| Start > 100 ms off | 17.79 % | **3.96 %** | 5.53 % |
| Start > 200 ms | 8.74 % | 1.27 % | **0.41 %** |
| Start > 500 ms | 1.78 % | 0.49 % | **0.13 %** |
| Start after a pause > 500 ms | 9.66 % | 2.84 % | **0.62 %** |
| End > 100 ms | 20.21 % | **4.13 %** | 5.87 % |
| End > 200 ms | 7.52 % | **1.12 %** | 1.59 % |
| End before a pause, median error | 71 ms | **25 ms** | **25 ms** |
| End before a pause > 200 ms | 20.40 % | **2.77 %** | 6.61 % |
| Words taken as not said | | 0.15 % | 0.05 % |

Starts over 0.5 s off, word by word: wav2vec2 is right in 428 where Swift is wrong, Swift in 95 where wav2vec2 is; for
the Conformer 448 and 22. `swift/compare.py` repeats it.

### Ends before pauses

A model knows which sound is the last, but not how long it lasts. `src/loudness.rs` looks near the end it gives for the
place where the sound falls half way, in decibels, from the word to the pause. The same recordings, before and after:

| | wav2vec2 | Conformer |
|---|---:|---:|
| End before a pause, median error | 40 → 25 ms | 78 → 25 ms |
| End before a pause > 100 ms | 11.91 → 10.65 % | 39.09 → 14.20 % |
| End before a pause > 200 ms | 2.53 → 2.77 % | 10.94 → 6.61 % |
| All ends > 100 ms | 5.57 → 4.65 % | 11.01 → 6.54 % |

The numbers in it were chosen on 16 recordings of speakers 1 to 8. Most of what is left is breath after a word, which is
loud too. wav2vec2 needs less help, so its ends are looked for in 0.16 s and those of the Conformer in 0.4 s. When the
pause is not 6 dB quieter than the word, as with music, the end of the model stays. Noise mixed into the recordings of
speakers 1 to 8 (Conformer, ends before a silence of 0.15 s or more, 82 ms without this): 22 ms as they are, 31 ms with
hiss at -30 dB, 57 ms at -20 dB, 32 ms with music at -20 dB, 53 ms at -10 dB.

## Chapter of 56 minutes on phones

| | Time | Speed | Peak memory |
|---|---:|---:|---:|
| iPhone 14 Pro, Conformer, Core ML | **10.3 s** | **324x** | 103 MiB |
| iPhone 14 Pro, wav2vec2, Core ML | 27.7 s | 121x | 87 MiB |
| iPhone 14 Pro, Conformer, ONNX, 4 threads | 33.7 s | 99x | 219 MiB |
| iPhone 14 Pro, Swift with `AppleRecognizer` | 72.9 s | 46x | 72 MiB |
| Redmi 10C, Conformer, ONNX, 4 threads | 229.6 s | 14.6x | 202 MiB |

The Conformer needs 6.7 s for the model on the Neural Engine, 3.1 s to decode the MP3 and 0.5 s to align. Its first load on
a phone takes 4 s, later ones 0.1 s. Core ML and ONNX Runtime give it the same times in the chapter: no start differs by
over 0.2 s, 0.13 % of the ends do.

The Redmi did not slow down. Both phones give the Conformer's times alike: 0.02 % of the words differ by over 0.2 s. The
memory the system uses for the Neural Engine may not be counted.

## What to know

- **Quiet speech.** The Conformer did not hear a quiet speaker for seconds on end, so every piece of sound is brought to
  one loudness. Of the 871 words of that recording 11 are still taken as not said, 39 before.
- **Silence.** With half precision wav2vec2 hears words in digital silence, so such pieces do not reach the model.
- **Conformer, Core ML or ONNX.** On the 18 recordings above both have 0.35 % of the starts over 0.2 s off and 1.9 % of the
  ends. Core ML takes 45 words as not said, INT8 13: nearly all are "yknow" and "hafta", as the corpus spells them. ONNX
  in full precision takes 48. Recordings of 0.5 to 6 s, shorter than the input of the model, come out the same too.
- wav2vec2 on Core ML may not use the CPU alone, where half precision gives NaN; anything not a number is an error.
- Probabilities are kept as a byte each: an hour takes 6 MB with wav2vec2 and 92 MB with the Conformer.

## Earlier measurements

They were made while the crate was written, some with other settings, before the two models had one interface.

### Results

Measured on a Mac with M2 Pro, CPU only, 4 threads. Accuracy: the first 100 s of nine Buckeye recordings, one of each
of speakers 9 to 17, 2866 words. Speed and memory: a podcast of 2 minutes. These accuracies are from before the times
were corrected, so they include a start that is 48 ms late.

| Window + context on each side | Start > 200 ms off | > 500 ms | Speed | Peak memory |
|---|---:|---:|---:|---:|
| 2 + 1 s | 1.64 % | 0.52 % | 17x | 272 MiB |
| **5 + 1 s** | 1.67 % | 0.42 % | 25x | 351 MiB |
| 10 + 1 s | 1.57 % | 0.45 % | 27x | 504 MiB |
| 15 + 2 s | 1.61 % | 0.49 % | 25x | 661 MiB |
| 20 + 2 s | 1.67 % | 0.45 % | 25x | 811 MiB |

The differences in accuracy are a few words, which is noise. 5 + 1 s is the default. With the times corrected:

| | > 200 ms off | > 500 ms |
|---|---:|---:|
| Start | 1.12 % | 0.42 % |
| End | 1.08 % | 0.38 % |
| End before a pause over 0.4 s (132 words) | 3.79 % | 3.03 % |
| Start, with the interviewer left in the recording | 1.29 % | 0.77 % |

A chapter of 56 minutes takes 135 s and 395 MiB, of which Viterbi takes 0.2 s.

`cargo run --release -p accuracy --bin buckeye -- MODEL CORPUS/s0901b ...` repeats the measurement. The licence of the corpus
forbids passing it on: keep it out of Git.

### On an iPhone with Core ML

The same model as FP16 for the Neural Engine, 180 MiB, made by `tools/export_coreml.py`. The Rust part is the same; the
app runs the model for it in pieces of 5 + 1 s. iPhone 14 Pro, the chapter of 56 minutes, in this order:

| Engine | Total | Speed | Peak | Thermal state |
|---|---:|---:|---:|---|
| Core ML, Neural Engine | **28.6 s** | 117x | 103 MiB | nominal |
| swift-forced-alignment with `AppleRecognizer` | 72.9 s | 46x | 72 MiB | fair after 20 s |
| Core ML, Neural Engine, warm phone | 38.8 s | 86x | 102 MiB | fair from the start |

A podcast of 2 minutes takes 1.2 s and 86 MiB on the Neural Engine, 4.8 s on the GPU, 4.4 s when Core ML chooses. The
first load after installing takes 2.2 s, later ones 0.1 s. After the model is freed 18 to 55 MiB are left.

- **`.cpuOnly` fails**: in FP16 the CPU gives NaN. The app reports it as an error.
- The memory the system uses for the Neural Engine may not be counted against the app.
- Accuracy on nine whole Buckeye recordings, measured on a Mac with a constant shift taken out and without skipping:
  1.34 % of the starts more than 0.2 s off and 0.43 % more than 0.5 s, against 1.34 % and 0.44 % with INT8.
- In the chapter 5 of 8775 starts differ from ONNX Runtime by more than 0.2 s, at most by 2.1 s, and one word more is
  taken as said.

### A lighter model for Android

The crate has the Conformer since. Two models were compared with wav2vec2 on 26 December 2026, with scripts in Python that do
the same search as the crate. Both have a fifth or less of its 95 million parameters.

| | wav2vec2-base INT8 | QuartzNet 15x5 FP32 | Conformer-CTC Small INT8 |
|---|---:|---:|---:|
| Licence of the weights | Apache-2.0 | NGC terms: not to be passed on | CC-BY-4.0 from NVIDIA |
| Size | 117 MiB | 72 MiB | 44 MiB |
| Hears | letters, 20 ms | letters, 20 ms | parts of words, 40 ms |
| Redmi 10C, 5 + 1 s, 4 threads | 2.3x, whole run | 11x, model alone | 17x, model alone |
| Peak memory there | 332 MiB | 103 MiB | 120 MiB |
| Start > 100 ms off | 4.0 % | 5.5 % | 5.5 % |
| Start > 200 ms off | 1.34 % | 0.80 % | 0.25 % |
| Start > 500 ms off | 0.44 % | 0.46 % | 0.05 % |
| End, median error | 21 ms | 33 ms | 28 ms |
| End > 200 ms off | 0.94 % | 1.48 % | 1.46 % |
| End before a pause, median error | 39 ms | 69 ms | 77 ms |
| End before a pause > 200 ms off | 2.3 % | 10.3 % | 10.3 % |
| Wrong or lost, everything said | 0.57 % | 0.46 % | 0.13 % |
| Wrong or lost, recording lacks 300 words | 0.60 % | 0.51 % | 0.12 % |
| Wrong or lost, recording lacks 10 x 5 words | 0.78 % | 0.55 % | 0.18 % |
| Unsaid words found, 10 x 5 | 94 % | 96 % | 91 % |
| Unsaid words found, 20 x 1 | 38 % | 38 % | 21 % |

Nine whole recordings of speakers 9 to 17, 12577 words. Constant shifts are taken out. The ends are corrected by the
last letters of the word, and end where the next word starts when it follows at once; the correction was fitted on
eight speakers and checked on the ninth. The costs of a skip were chosen for every model on six recordings of speakers
1 to 8. "Wrong" is more than 0.5 s. Windows are 5 + 1 s for wav2vec2 and 15 + 2 s for
the others, but 5 + 1 s for the Conformer in the last five rows.

- **The Conformer does not hear some speech.** In one of 15 speakers (05, whose recording served to choose the costs) it
  gives nothing for seconds on end: 22 of 19328 words with windows of 5 + 1 s, 60 with 15 + 2 s. The others have no such
  places.
- In the chapter of 56 minutes its starts and those of QuartzNet differ from wav2vec2 by more than 0.5 s in 0.03 % and
  0.01 % of the words. Of the 30 words Whisper does not hear either it finds 18 and QuartzNet 25. The Conformer takes no word as not said that wav2vec2 heard.
- The ready ONNX file (`csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small`) has the weights and the vocabulary of
  `nvidia/stt_en_conformer_ctc_small`: all 229 tensors compared are equal.
- [NGC's terms](https://developer.nvidia.com/legal/terms) allow use "for your use only" and forbid passing on or changing
  what has no licence of its own. The page of QuartzNet names none. Copies on Hugging Face say CC-BY-4.0 without a reason.

### On the NPU of a Snapdragon

HONOR 400 Pro, Snapdragon 8 Gen 3, Android 16, with version 2 of `benchmarks/android`. Speed of the model alone, without
decoding and features, 5 s of every 7 s counted:

| | Speed | Same symbols as on a computer | First load, later loads | Peak memory |
|---|---:|---:|---:|---:|
| Conformer, NPU | **443x** | 100 % | 10.3 s, 0.2 s | 637 MB |
| Conformer INT8, CPU | 37x | 100 % | 1.0 s | 265 MB |
| wav2vec2, NPU | 23x | 99.1 % | 112.7 s, 0.7 s | 2328 MB |
| wav2vec2 INT8, CPU | 10x | 96.3 % | 0.3 s | 517 MB |

None slowed down in 20 s. wav2vec2 on the NPU is slower than the Conformer on the CPU, so Android gets the Conformer.

The first version had 275x and only 78.9 % for the Conformer, and the compiler refused wav2vec2. The NPU counts with
16-bit floats, which end at 65504. The Conformer spells out its layer norms, and nine of the 80 squares inside go beyond
that, up to 460 million. `tools/half_precision.py` rounds every step to 16 bits on a computer and foresaw it: 81.7 % for
the first version, 100 % and 99 % for the second. That one puts one operation for each norm and scales its input, cuts the
long convolutions of wav2vec2 into slices, as Qualcomm does for WavLM, and scales one product in its last layer. The NPU
needs `ADSP_LIBRARY_PATH` set to the app's library folder: what ONNX Runtime sets by itself does not work.

### On phones with ONNX Runtime

Release builds, 26 December 2026, a process for every run. The word times are those of the Mac, to one frame at most.

A podcast of 2 minutes, whole run with loading:

| Engine | iPhone 14 Pro | Peak | Redmi 10C (Snapdragon 680) | Peak |
|---|---:|---:|---:|---:|
| Rust 2 + 1 s, 2 threads | 13.2 s, 9x | 274 MiB | 124.4 s, 1.0x | 252 MiB |
| Rust 2 + 1 s, 4 threads | 11.5 s, 10x | 274 MiB | 73.5 s, 1.6x | 252 MiB |
| Rust 5 + 1 s, 2 threads | 10.1 s, 12x | 353 MiB | 91.3 s, 1.3x | 332 MiB |
| Rust 5 + 1 s, 4 threads | 8.3 s, 15x | 354 MiB | 53.3 s, 2.3x | 332 MiB |
| Rust 5 + 1 s, 8 threads | | | 43.9 s, 2.7x | 331 MiB |
| swift-forced-alignment | 1.2 s | 21 MiB | | |
| The same with `AppleRecognizer` | 1.5 s | 18 MiB | | |

The chapter of 56 minutes on the iPhone, in this order without a rest, so the last two began with a warm phone:

| Engine | Total | Speed | Peak | Thermal state |
|---|---:|---:|---:|---|
| Rust 5 + 1 s, 4 threads | 300.9 s | 11x | 371 MiB | fair after 200 s |
| swift-forced-alignment | 68.3 s | 49x | 106 MiB | fair from the start |
| The same with `AppleRecognizer` | 85.8 s | 39x | 69 MiB | fair from the start |

The model takes 295 of the 301 s and Viterbi 0.4 s. A minute of sound takes 4.1 s at first and 5.7 s from the 13th
minute on. Apple's recognizer runs in a process of the system, whose memory is not counted here. A second after the
model is freed the app still holds 265 to 275 MiB on the iPhone, against 26 MiB on the Redmi. It is no leak: five rounds of
loading and freeing leave 267 MiB each time.

```sh
TEAM=... benchmarks/phones/ios/build.sh DEVICE && benchmarks/phones/ios/run.sh DEVICE chapter coreml    # or: short, conformer 5 1 4, swift-apple
benchmarks/phones/android.sh SERIAL chapter 5 1 4
```

### When the text and the recording differ

Every word has a status: `Aligned`; `Estimated`, a word without letters the model knows, whose time is shared out
between its neighbours; or `NotSpoken`, a word the recording does not say. A passage is taken as not said when that
costs less than finding its letters in the sound: 50 once and 4 a letter. The costs were chosen on 12 recordings of
speakers 1 to 8.

The check: 18 whole recordings of speakers 9 to 17, 25761 words, with passages taken out of the recording or the text at
random places, three times. "Lost" are words that are said but taken as not said. "Wrong" starts are more than 0.5 s off
or lost. "Found" is the share of the unsaid words that were taken as such, "precise" the share of the words taken as
such that are really not said.

| Difference | Wrong, no skipping | Wrong | Lost | Found | Precise |
|---|---:|---:|---:|---:|---:|
| None | 0.31 % | 0.45 % | 0.14 % | | |
| Recording lacks 3 passages of 60 words | 7.66 % | 0.52 % | 0.21 % | 99.7 % | 98.6 % |
| Recording lacks 300 words | 15.66 % | 0.48 % | 0.18 % | 99.97 % | 99.3 % |
| Phrase of 4 words not said in 6 of 12 places | 0.76 % | 0.53 % | 0.20 % | 97.4 % | 89.0 % |
| Phrase of 12 words not said in 6 of 12 places | 2.90 % | 0.51 % | 0.20 % | 99.1 % | 96.0 % |
| 1000 words of another recording written in front | 45.17 % | 0.46 % | 0.16 % | 99.99 % | 99.8 % |
| Recording lacks 5 passages of 15 words | 3.10 % | 0.53 % | 0.22 % | 98.6 % | 96.1 % |
| Recording lacks 10 passages of 5 words | 1.69 % | 0.63 % | 0.33 % | 98.0 % | 91.6 % |
| Recording lacks 10 passages of 2 words | 0.56 % | 0.66 % | 0.31 % | 82.0 % | 79.0 % |
| Recording lacks 20 single words | 0.41 % | 0.67 % | 0.32 % | 41.2 % | 64.3 % |
| Text lacks 3 passages of 60 words | 0.58 % | 0.72 % | 0.14 % | | |
| Text lacks 300 words | 0.49 % | 0.65 % | 0.16 % | | |
| Phrase of 4 words not written in 6 of 12 places | 0.38 % | 0.51 % | 0.13 % | | |
| Phrase of 12 words not written in 6 of 12 places | 0.54 % | 0.70 % | 0.17 % | | |
| 1000 words of another recording said in front | 0.43 % | 0.57 % | 0.14 % | | |

The passages are cut out of what the model heard, not out of the sound, so the model does not hear the seams.

In the chapter of 56 minutes 30 of 8775 words, in 14 places, are taken as not said. Whisper hears none of them either;
17 are a note of the publisher. This says nothing of unsaid words that were not found.

Taking badly matching words next to a passage as not said too found up to 2 points more of short passages, but lost
half as many words again, so it is not done.

```sh
cargo run --release -p accuracy --bin emissions -- MODEL CORPUS/s0901b ...    # once: saves what the model hears to .tmp
cargo run --release -p accuracy --bin mismatch -- conformer CORPUS/s0901b ... # or wav2vec2; SKIP=inf looks for every word
```

### Core ML must stay off in ONNX Runtime

`ort` adds Core ML by itself on Apple devices. It takes parts of the graph, which costs 7 GB instead of 0.7 GB with a
window of 15 s and halves the speed. `Model::load` asks for `AutoDevicePolicy::PreferCPU`.

### Not done

- Telling breath after a word from the word.
- Single words that are not said are found less than half of the time; the others get a time next to their neighbours.
- Roman numerals are read as letters.
- Swift and Kotlin bindings, progress and cancellation.
