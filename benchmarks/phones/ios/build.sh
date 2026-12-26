#!/bin/sh
# Builds the app and installs it: TEAM=... benchmarks/phones/ios/build.sh DEVICE
# TEAM is the identifier of your Apple developer team. Put short.mp3, short.txt, chapter.mp3 and chapter.txt, recordings
# with their texts, into benchmarks/phones/fixtures.
set -e
cd "$(dirname "$0")"
mkdir -p Fixtures
cp -c ../../../models/conformer-ctc-small-en-int8.onnx Fixtures/conformer.onnx
rm -rf Fixtures/conformer.mlmodelc
xcrun coremlcompiler compile ../../../models/conformer-ctc-small-en.mlpackage Fixtures >/dev/null
mv Fixtures/conformer-ctc-small-en.mlmodelc Fixtures/conformer.mlmodelc
cp -c ../fixtures/* Fixtures/
IPHONEOS_DEPLOYMENT_TARGET=18.0 CARGO_PROFILE_RELEASE_STRIP=debuginfo cargo build --release --lib -p phone-bench \
    --target aarch64-apple-ios --target-dir ../../../target
# "none" instead of a device only builds.
case $1 in none) destination=generic/platform=iOS ;; *) destination=id=$1 ;; esac
xcodegen generate --quiet
xcodebuild -project AlignBench.xcodeproj -scheme AlignBench -configuration Release -destination "$destination" \
    -derivedDataPath ../../../target/xcode DEVELOPMENT_TEAM="${TEAM:?}" -allowProvisioningUpdates -quiet build
[ "$1" = none ] || xcrun devicectl device install app --device "$1" ../../../target/xcode/Build/Products/Release-iphoneos/AlignBench.app
