#!/bin/bash
# Source the SDP and build First Sound for QNX x86_64. Full log in build/build_x86_64.log
cd $P || exit 1
source ~/qnx800/qnxsdp-env.sh >/dev/null
rm -rf build/x86_64
make TARGET=x86_64 > build/build_x86_64.log 2>&1
rc=$?
echo "make exit=$rc; warnings=$(grep -c 'warning:' build/build_x86_64.log); errors=$(grep -c 'error:' build/build_x86_64.log)"
grep -E "warning:|error:" build/build_x86_64.log | head -20
file build/x86_64/* | sed 's/, BuildID.*//'
