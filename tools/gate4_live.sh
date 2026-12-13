#!/bin/bash
# Gate 4, parts 3 and 4: nzeved on QNX, live from /dev/vsnd/pcm0c, plus the degenerate path and the /dev/nzeve probe.
#  live: a playlist through the private Pulse server: 6 normal clips while "enrol bearing 6" runs, n5 again as a
#        buffer (enrolment starts a few seconds after the feed, so it ends inside the buffer, never in a held-out
#        clip), then 2 held-out normals, 4 anomalies, the whine clip twice, and 2 normals to show recovery.
#        Every /dev/nzeve line carries at= (its window's stream position); tools/gate4_live_check.py maps it to clips.
#  degenerate: nzeved replaying a silent WAV; enrolment must end in state=enrol-degenerate, not a score.
#  probe: nzeve-probe against nzeved -H 60 (no score lands during the checks).
# Artefacts in evidence/gate4/. Exits non-zero on any failure.
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate4; D=$P/data/gate4
mkdir -p $O
# One suite at a time: a second copy's vm_stop and fs_pulse would kill this run's guest and audio (2026-12-09).
exec 9>/tmp/gate4_live.lock; flock -n 9 || { echo "FATAL: another gate4_live.sh is running"; exit 3; }
g() { timeout 90 bash $S "$@" </dev/null; }   # no guest command may hang the suite
FAILS=0
ok()  { echo "CHECK PASS: $*"; }
bad() { echo "CHECK FAIL: $*"; FAILS=$((FAILS + 1)); }
waitgone() { g 'n=0; while pidin -p '"$1"' 2>/dev/null | grep -q '"$1"' && [ $n -lt 100 ]; do sleep 0.1; n=$((n+1)); done'; }

bash $T/vm_stop.sh
bash $T/fs_pulse.sh start >/dev/null || { echo "FATAL: pulse"; exit 2; }
[ "$1" = nobuild ] || { bash $T/qnx_build.sh | head -1; bash $T/mkvm.sh | head -1; }
AUDIO=local LOCAL_MIX=off bash $T/vm_boot.sh >/dev/null 2>&1
for i in $(seq 1 40); do g true && break; sleep 3; done
g 'io-vsnd </dev/null >/tmp/vsnd.log 2>&1 & sleep 3; grep ready /tmp/vsnd.log'

echo "== live: nzeved on /dev/vsnd/pcm0c"
g 'nzeved </dev/null >/tmp/nz.log 2>&1 & sleep 2; cat /tmp/nz.log'
# guest-side reader: one line per score, stamped with the guest clock (whole seconds)
# cat reads whole lines (a shell read can issue 1-byte reads, and nzeved hands each line out once per read).
# The reader runs from a script file as one background command: a backgrounded subshell pipeline kept the ssh
# session open on QNX.
printf '%s\n' '#!/bin/sh' 'cat /dev/nzeve | while read l; do echo "$(date +%s) $l"; done >> /tmp/scores.log' > /tmp/nz_reader.sh
timeout 60 bash $S 'cat > /tmp/nz_reader.sh' < /tmp/nz_reader.sh
g 'rm -f /tmp/scores.log; sh /tmp/nz_reader.sh </dev/null >/dev/null 2>&1 &'
# n5 and n4 replayed after enrolment form a 20 s buffer: enrolment starts when the enrol command lands, a few
# seconds into the feed, so its sixth window ends inside the buffer, never in a held-out clip.
timeout 400 python3 $T/playlist_feed.py /tmp/fs-pulse/vsndmic $O/live_timeline.json --tail 20 \
  $D/n0_16k.wav $D/n1_16k.wav $D/n2_16k.wav $D/n3_16k.wav $D/n4_16k.wav $D/n5_16k.wav $D/n5_16k.wav $D/n4_16k.wav \
  $D/n6_16k.wav $D/n7_16k.wav $D/a0_16k.wav $D/a1_16k.wav $D/a2_16k.wav $D/a3_16k.wav \
  $D/x0_whine_16k.wav $D/x0_whine_16k.wav $D/n7_16k.wav $D/n6_16k.wav &
FEED=$!
g 'echo "enrol bearing 6" > /dev/nzeve'
wait $FEED
sleep 25   # the feed has stopped: the driver reports a dead device and nzeved must publish state=no-audio
g 'cat /tmp/scores.log' > $O/live_scores.log
echo "score lines: $(wc -l < $O/live_scores.log)"
grep -q "state=no-audio" $O/live_scores.log && ok "after the audio stops, /dev/nzeve reports state=no-audio: $(grep -c state=no-audio $O/live_scores.log) lines" || bad "no-audio state"
g 'cat /dev/vsnd/stats' > $O/vsnd_stats_live.txt; grep "^stream 1" $O/vsnd_stats_live.txt
g 'cat /tmp/vsnd.log' > $O/vsnd_log_live.txt
python3 $T/gate4_live_check.py $O || bad "live check"

echo "== degenerate: nzeved replays a silent WAV; enrolment must report enrol-degenerate"
python3 -c "import numpy as np, soundfile as sf; sf.write('$O/silence.wav', np.zeros(16000*12, np.int16), 16000, subtype='PCM_16')"
bash $S 'cat > /data/silence.wav' < $O/silence.wav
g 'slay -f nzeved'; waitgone nzeved
g 'nzeved -s /data/silence.wav -H 1 </dev/null >/tmp/nz2.log 2>&1 & sleep 12; echo "enrol quiet 4" > /dev/nzeve; sleep 50; head -n 5 /dev/nzeve' > $O/degenerate.txt; DRC=$?; cat $O/degenerate.txt
[ $DRC = 0 ] && grep -q "state=enrol-degenerate" $O/degenerate.txt && ok "identical enrolment windows give state=enrol-degenerate, not a score" || bad "degenerate path"

echo "== probe: nzeve-probe against nzeved -H 60"
g 'slay -f nzeved'; waitgone nzeved
g 'nzeved -H 60 </dev/null >/tmp/nz3.log 2>&1 & sleep 3; nzeve-probe all' | tee $O/probe.txt
grep -q "NZEVE PROBE: ALL PASS" $O/probe.txt && ok "every /dev/nzeve contract check passes" || bad "probe"
g 'cat /tmp/nz.log /tmp/nz2.log /tmp/nz3.log' > $O/nzeved_logs.txt

g 'slay -f nzeved'
bash $T/vm_stop.sh; bash $T/fs_pulse.sh stop >/dev/null
echo; [ $FAILS = 0 ] && echo "GATE 4 LIVE: ALL CHECKS PASS" || echo "GATE 4 LIVE: $FAILS CHECK(S) FAILED"
exit $FAILS
