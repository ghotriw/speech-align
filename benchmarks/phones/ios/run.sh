#!/bin/sh
# One run on the phone, which must be unlocked: benchmarks/phones/ios/run.sh DEVICE short coreml
device=$1; shift
xcrun devicectl device process launch --console --terminate-existing --device "$device" io.github.ghotriw.AlignBench "$@" 2>&1 |
    grep -E "RESULT|rror|ocked|denied|terminated" | sed 's/^RESULT //'
