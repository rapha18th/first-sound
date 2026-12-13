#!/bin/bash
# Stop every First Sound guest, whether or not its pidfile survived (mkvm.sh rebuilds output/ and deletes it).
# SIGTERM lets QEMU close audio backends cleanly, so the wav backend writes its final header.
pkill -TERM -f "qemu-system-x86_64.*output/ifs.bin" 2>/dev/null
for i in $(seq 1 40); do
  pgrep -f "qemu-system-x86_64.*output/ifs.bin" >/dev/null || exit 0
  sleep 0.25
done
echo "vm_stop: guest still running after 10 s, killing"
pkill -KILL -f "qemu-system-x86_64.*output/ifs.bin"
