#!/bin/bash
# Where does live-feed audio go missing? A 210 s time-code feed (tools/ramp_feed.py) through the private Pulse
# server, one continuous guest recording from /dev/vsnd/pcm0c, then tools/gap_decode.py maps every gap in feed time.
# Same boot as gate4_live.sh. Artefacts in evidence/gate4/gap_*.
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate4
exec 9>/tmp/gate4_live.lock; flock -n 9 || { echo "FATAL: another suite is running"; exit 3; }
g() { bash $S "$@" </dev/null; }
DUR=${DUR:-210}
bash $T/vm_stop.sh
bash $T/fs_pulse.sh start >/dev/null || exit 2
AUDIO=local LOCAL_MIX=off QEMU_TIMER=$QEMU_TIMER bash $T/vm_boot.sh >/dev/null 2>&1
for i in $(seq 1 40); do g true && break; sleep 3; done
g 'io-vsnd </dev/null >/tmp/vsnd.log 2>&1 & sleep 3; grep ready /tmp/vsnd.log'
# the recorder opens first (as nzeved does), then the feed starts
g "dd if=/dev/vsnd/pcm0c of=/tmp/gap.raw bs=640 count=$(( (DUR + 15) * 50 )) </dev/null >/tmp/dd.log 2>&1 &"
sleep 3
python3 $T/ramp_feed.py /tmp/fs-pulse/vsndmic --total $DUR --t0file /tmp/gap_t0 --lead ${LEAD:-1.0}
sleep 20
g 'slay -f dd; sleep 1; ls -l /tmp/gap.raw; cat /dev/vsnd/stats | grep "^stream 1"' | tee $O/gap${LEAD:-1.0}t${QEMU_TIMER:-d}__stats.txt
g 'cat /tmp/gap.raw' > $O/gap${LEAD:-1.0}t${QEMU_TIMER:-d}.raw
g 'cat /tmp/vsnd.log' > $O/gap${LEAD:-1.0}t${QEMU_TIMER:-d}__vsnd_log.txt
cp /tmp/fs-pulse/pulse.log $O/gap${LEAD:-1.0}t${QEMU_TIMER:-d}__pulse_log.txt 2>/dev/null
bash $T/vm_stop.sh; bash $T/fs_pulse.sh stop >/dev/null
python3 $T/gap_decode.py $O/gap${LEAD:-1.0}t${QEMU_TIMER:-d}.raw $DUR
