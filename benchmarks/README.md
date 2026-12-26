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

The same 18 whole recordings of the Buckeye Corpus, speakers 9 to 17, 25761 words. The Swift package runs with eSpeak-NG
and `AppleRecognizer`, speech-align with ONNX Runtime. A word taken as not said counts as an error.

| | Swift | speech-align |
|---|---:|---:|
| Start > 100 ms off | 17.79 % | **5.53 %** |
| Start > 200 ms | 8.74 % | **0.41 %** |
| Start > 500 ms | 1.78 % | **0.13 %** |
| Start after a pause > 500 ms | 9.66 % | **0.62 %** |
| End > 100 ms | 20.21 % | **5.87 %** |
| End > 200 ms | 7.52 % | **1.59 %** |
| End before a pause, median error | 71 ms | **25 ms** |
| End before a pause > 200 ms | 20.40 % | **6.61 %** |

Of the starts over 0.5 s off speech-align is right in 448 where Swift is wrong, and Swift in 22 where speech-align is.
`swift/compare.py` repeats it.

Core ML has the same errors as ONNX Runtime: 0.35 % of the starts over 0.2 s and 1.9 % of all ends. It takes 45 words as
not said, INT8 with ONNX Runtime 13. Nearly all of them are "yknow" and "hafta", as the corpus spells them, and ONNX in
full precision takes 48. Recordings of 0.5 to 6 s, shorter than the input of the Core ML model, come out the same too.

## Chapter of 56 minutes on phones

| | Time | Speed | Peak memory |
|---|---:|---:|---:|
| iPhone 14 Pro, Core ML | **10.3 s** | **324x** | 103 MiB |
| iPhone 14 Pro, ONNX, 4 threads | 33.2 s | 101x | 219 MiB |
| iPhone 14 Pro, Swift with `AppleRecognizer` | 72.9 s | 46x | 72 MiB |
| Redmi 10C, ONNX, 4 threads | 229.6 s | 14.6x | 202 MiB |

With Core ML the model takes 6.7 s on the Neural Engine, decoding the MP3 3.1 s and the alignment 0.5 s. The first load on
a phone takes 4 s, later ones 0.1 s. The memory the system uses for the Neural Engine may not be counted.

Neither phone slowed down. Core ML and ONNX Runtime agree: no start differs by over 0.2 s, 0.13 % of the ends do. So do
the two phones, but for 0.02 % of the words.

```sh
TEAM=... benchmarks/phones/ios/build.sh DEVICE && benchmarks/phones/ios/run.sh DEVICE chapter coreml    # or: short, onnx 5 1 4, swift-apple
benchmarks/phones/android.sh SERIAL chapter 5 1 4
```

## When the text and the recording differ

Every word has a status: `Aligned`; `Estimated`, a word without letters the model knows, whose time is shared out
between its neighbours; or `NotSpoken`, a word the recording does not say. A passage is taken as not said when that
costs less than finding its letters in the sound: 10 once and 8 a part of a word.

The 18 recordings again, with passages taken out of the recording or the text at random places, three times. "Lost" are
words that are said but taken as not said. "Wrong" starts are more than 0.5 s off or lost. "Found" is the share of the
unsaid words that were taken as such, "precise" the share of the words taken as such that are really not said.

| Difference | Wrong | Lost | Found | Precise |
|---|---:|---:|---:|---:|
| None | 0.13 % | 0.05 % | | |
| Recording lacks 3 passages of 60 words | 0.16 % | 0.09 % | 99.1 % | 99.4 % |
| Recording lacks 300 words | 0.12 % | 0.06 % | 99.9 % | 99.8 % |
| Phrase of 4 words not said in 6 of 12 places | 0.18 % | 0.08 % | 97.2 % | 95.1 % |
| Phrase of 12 words not said in 6 of 12 places | 0.18 % | 0.09 % | 98.7 % | 98.2 % |
| 1000 words of another recording written in front | 0.13 % | 0.05 % | 99.97 % | 99.9 % |
| Recording lacks 5 passages of 15 words | 0.17 % | 0.09 % | 97.0 % | 98.3 % |
| Recording lacks 10 passages of 5 words | 0.22 % | 0.13 % | 92.6 % | 96.2 % |
| Recording lacks 10 passages of 2 words | 0.17 % | 0.09 % | 54.1 % | 89.0 % |
| Recording lacks 20 single words | 0.19 % | 0.11 % | 20.7 % | 73.4 % |
| Text lacks 3 passages of 60 words | 0.27 % | 0.05 % | | |
| Text lacks 300 words | 0.21 % | 0.05 % | | |
| Phrase of 4 words not written in 6 of 12 places | 0.20 % | 0.06 % | | |
| Phrase of 12 words not written in 6 of 12 places | 0.28 % | 0.06 % | | |
| 1000 words of another recording said in front | 0.21 % | 0.05 % | | |

The passages are cut out of what the model heard, not out of the sound, so the model does not hear the seams.

```sh
cargo run --release -p accuracy --bin emissions -- MODEL CORPUS/s0901b ... # once: saves what the model hears to .tmp
cargo run --release -p accuracy --bin mismatch -- CORPUS/s0901b ...        # SKIP=inf looks for every word
```

## Ends before pauses

The model knows which sound is the last, but not how long it lasts. `src/loudness.rs` looks near the end it gives for the
place where the sound falls half way, in decibels, from the word to the pause. The 18 recordings, before and after:

| | Model alone | With loudness |
|---|---:|---:|
| End before a pause, median error | 78 ms | **25 ms** |
| End before a pause > 100 ms | 39.09 % | **14.20 %** |
| End before a pause > 200 ms | 10.94 % | **6.61 %** |
| All ends > 100 ms | 11.01 % | **6.54 %** |

The numbers in it were chosen on 16 recordings of speakers 1 to 8. Most of what is left is breath after a word, which is
loud too. When the pause is not 6 dB quieter than the word, as with music, the end of the model stays. Noise mixed into
the recordings of speakers 1 to 8, ends before a silence of 0.15 s or more, 82 ms with the model alone: 22 ms as they
are, 31 ms with hiss at -30 dB, 57 ms at -20 dB, 32 ms with music at -20 dB, 53 ms at -10 dB.

## Why this model

wav2vec2-base-960h was the first model of this crate, which had both until commit 00fcd16. It hears letters every 20 ms,
the Conformer parts of words every 40 ms. The same recordings:

| | wav2vec2-base-960h | Conformer-CTC Small |
|---|---:|---:|
| Core ML, ONNX INT8 | 180, 117 MiB | **26, 44 MiB** |
| Chapter, iPhone 14 Pro, Core ML | 27.7 s | **10.3 s** |
| Chapter, iPhone 14 Pro, ONNX | 301 s | **33 s** |
| Start > 100 ms off | **3.96 %** | 5.53 % |
| Start > 200 ms | 1.27 % | **0.41 %** |
| Start > 500 ms | 0.49 % | **0.13 %** |
| End > 200 ms | **1.12 %** | 1.59 % |
| End before a pause > 200 ms | **2.77 %** | 6.61 % |
| Single words that are not said, found | **41 %** | 21 % |

QuartzNet 15x5 was as good as either, but [NGC's terms](https://developer.nvidia.com/legal/terms) allow use "for your use
only" and forbid passing on what has no licence of its own. The page of QuartzNet names none.

## On the NPU of a Snapdragon

HONOR 400 Pro, Snapdragon 8 Gen 3, Android 16, with an earlier version of `benchmarks/android`, which had wav2vec2 too.
Speed of the model alone, without decoding and features, 5 s of every 7 s counted:

| | Speed | Same symbols as on a computer | First load, later loads | Peak memory |
|---|---:|---:|---:|---:|
| Conformer, NPU | **443x** | 100 % | 10.3 s, 0.2 s | 637 MB |
| Conformer INT8, CPU | 37x | 100 % | 1.0 s | 265 MB |
| wav2vec2, NPU | 23x | 99.1 % | 112.7 s, 0.7 s | 2328 MB |
| wav2vec2 INT8, CPU | 10x | 96.3 % | 0.3 s | 517 MB |

None slowed down in 20 s. The crate does not use this NPU yet.

Before a change of the model the NPU had 275x and only 78.9 %. It counts with 16-bit floats, which end at 65504. The model
spells out its layer norms, and nine of the 80 squares inside go beyond that, up to 460 million. `android/tools/half_precision.py` rounds every step to 16 bits on a computer and foresaw it with 81.7 %. Now
one operation stands for each norm and its input is scaled, which gives 100 % there and on the phone. The Core ML model is
made of the same graph.

The NPU needs `ADSP_LIBRARY_PATH` set to the app's library folder: what ONNX Runtime sets by itself does not work.

## What to know

- **Quiet speech.** The model did not hear a quiet speaker for seconds on end, so every piece of sound is brought to one
  loudness. Of the 871 words of that recording 11 are still taken as not said, 39 before.
- **The ONNX file** (`csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small`) has the weights and the vocabulary of
  `nvidia/stt_en_conformer_ctc_small`: all 229 tensors compared are equal.
- **Core ML must stay off in ONNX Runtime.** `ort` adds it by itself on Apple devices. It takes parts of the graph, which
  cost ten times the memory and half the speed with wav2vec2. `Model::load` asks for `AutoDevicePolicy::PreferCPU`.

## Not done

- Telling breath after a word from the word.
- Finding single words that are not said.
- Roman numerals are read as letters.
- Swift and Kotlin bindings, progress and cancellation.
