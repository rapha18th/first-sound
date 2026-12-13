#!/bin/bash
# The degenerate stage of gate4_live.sh on its own (round 6 condition 4): it must end by itself, exit 0.
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate4
g() { timeout 90 bash $S "$@" </dev/null; }
AUDIO=wav bash $T/vm_boot.sh >/dev/null 2>&1
for i in $(seq 1 40); do g true && break; sleep 3; done
bash $S 'cat > /data/silence.wav' < $O/silence.wav
g 'nzeved -s /data/silence.wav -H 1 </dev/null >/tmp/nz2.log 2>&1 & sleep 12; echo "enrol quiet 4" > /dev/nzeve; sleep 50; head -n 5 /dev/nzeve' > $O/degenerate.txt; DRC=$?
cat $O/degenerate.txt; echo "exit $DRC"
[ $DRC = 0 ] && grep -q "state=enrol-degenerate" $O/degenerate.txt && echo "CHECK PASS: degenerate path ends cleanly" || echo "CHECK FAIL: degenerate"
bash $T/vm_stop.sh
