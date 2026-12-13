#!/bin/bash
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh
g() { timeout 90 bash $S "$@" </dev/null; }
pgrep -af "qemu-system" | grep -o "audiodev [^ ]*"
for i in $(seq 1 40); do g true && break; sleep 3; done
g 'io-vsnd </dev/null >/tmp/vsnd.log 2>&1 & sleep 3; grep ready /tmp/vsnd.log'
g 'vsnd-tone -f 440 -s 3 >/dev/null 2>&1; echo "tone exit $?"'
g 'dd if=/dev/vsnd/pcm0c of=/tmp/m.raw bs=640 count=150 2>/dev/null; echo "capture exit $?"; ls -l /tmp/m.raw'
g 'cat /dev/vsnd/stats' | grep -E "^stream" | grep -oE "stream [0-9] [a-z]+|underruns [0-9]+|drops [0-9]+|periods [0-9]+|tx_errors [0-9]+|stalls [0-9]+" | paste -sd' '
bash $T/vm_stop.sh
