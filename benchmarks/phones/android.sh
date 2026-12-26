#!/bin/sh
# Builds the benchmark, copies it to /data/local/tmp/align and runs it there:
#     benchmarks/phones/android.sh SERIAL short 5 1 4 [conformer-ctc-small-int8|wav2vec2-base-960h-int8]
# It takes benchmarks/phones/fixtures/short.mp3 and short.txt: bring your own. NDK is the folder of the Android NDK.
set -e
cd "$(dirname "$0")/../.."
serial=$1 name=$2 window=$3 context=$4 threads=$5 model=${6:-conformer-ctc-small-int8}
tools=${NDK:-/opt/homebrew/share/android-ndk}/toolchains/llvm/prebuilt/darwin-x86_64
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$tools/bin/aarch64-linux-android33-clang"
CARGO_PROFILE_RELEASE_STRIP=debuginfo cargo build --quiet --release --bin phone-bench -p phone-bench \
    --target aarch64-linux-android --target-dir target
folder=/data/local/tmp/align
adb -s "$serial" shell mkdir -p $folder
# --sync copies only what changed.
adb -s "$serial" push --sync target/aarch64-linux-android/release/phone-bench \
    "$tools/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "models/$model.onnx" \
    "benchmarks/phones/fixtures/$name.mp3" "benchmarks/phones/fixtures/$name.txt" $folder/ >/dev/null 2>&1
heat() { adb -s "$serial" shell dumpsys battery | awk '/temperature/{print $2 / 10}'; }
before=$(heat)
adb -s "$serial" shell "cd $folder && LD_LIBRARY_PATH=. ./phone-bench $model.onnx \
    $name.mp3 $name.txt $window $context $threads $name-$window-$context-$threads.tsv"
echo "battery $before -> $(heat) °C"
