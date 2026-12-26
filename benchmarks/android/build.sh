#!/bin/sh
# Downloads the models on the first run, builds the app and, with a phone attached, installs it.
# Needs JDK 21 and the Android SDK; ANDROID_HOME points to the SDK.
set -e
cd "$(dirname "$0")"
./fetch-models.sh
./gradlew assembleRelease --console=plain
apk=app/build/outputs/apk/release/app-release.apk
echo "Built $(pwd)/$apk"
if command -v adb >/dev/null && [ "$(adb devices | grep -c 'device$')" = 1 ]; then adb install -r $apk; fi
