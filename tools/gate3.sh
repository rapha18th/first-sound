#!/bin/bash
# Gate 3: capture. Deterministic: a private PulseAudio server (tools/fs_pulse.sh) feeds a time-coded 16 kHz signal
# (tools/ramp_feed.py: every sample = feed index // 4, a 200 ms 1 kHz marker spliced at feed time 25.0 s) into a pipe
# source; QEMU's input mixer is off, so the path is bit-exact and each captured sample says when it was fed.
# Tests: fresh and continuous recordings; the marker at exactly 25.000 s; fresh after idle with no reader;
# a slow reader (overrun control); SIGINT during one large blocking read; a starved device (RX fault injection).
# tools/gate3_check.py judges the recordings. Exits non-zero on any failure.
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate3
mkdir -p $O; rm -f $O/g3_*.raw $O/g3_times.txt
FAILS=0
ok()  { echo "CHECK PASS: $*"; }
bad() { echo "CHECK FAIL: $*"; FAILS=$((FAILS + 1)); }
g()   { bash $S "$@" </dev/null; }
cf()  { g 'cat /dev/vsnd/stats' | awk -v F="$1" '/^stream 1 /{for(i=1;i<=NF;i++) if($i==F) print $(i+1)}'; }
at()  { sleep $(echo "$T0 + $1 - $(date +%s.%N)" | bc); }   # wait for host feed time $1
fresh_boot() {   # fresh_boot "<io-vsnd options>": cold-boot the guest and start one driver (no restart quirks)
  bash $T/vm_stop.sh
  AUDIO=local LOCAL_MIX=off bash $T/vm_boot.sh >/dev/null 2>&1
  for i in $(seq 1 40); do g true && break; sleep 3; done
  g "io-vsnd $1 </dev/null >/tmp/vsnd.log 2>&1 & sleep 3; grep -E 'TEST FAULT|ready' /tmp/vsnd.log"
}
rec() {   # rec <label> <seconds>: one open, one dd; logs host request and end times
  local s; s=$(date +%s.%N)
  g "dd if=/dev/vsnd/pcm0c of=/tmp/r.raw bs=640 count=$(( $2 * 50 )) 2>/dev/null; cat /tmp/r.raw" > $O/g3_$1.raw
  echo "$1 $(echo "$s - $T0" | bc) $(echo "$(date +%s.%N) - $T0" | bc)" >> $O/g3_times.txt
}

bash $T/vm_stop.sh
B=$(bash $T/qnx_build.sh | head -1); echo "$B"; echo "$B" | grep -q "exit=0; warnings=0" || { echo "FATAL: build"; exit 2; }
M=$(bash $T/mkvm.sh | head -1); echo "$M"; echo "$M" | grep -q "exit=0" || { echo "FATAL: image"; exit 2; }
bash $T/fs_pulse.sh start || { echo "FATAL: private pulse server"; exit 2; }
AUDIO=local LOCAL_MIX=off bash $T/vm_boot.sh >/dev/null 2>&1
PID=$(pgrep -f "qemu-system-x86_64.*output/ifs.bin" | head -1); [ -n "$PID" ] || { echo "FATAL: qemu"; exit 2; }
echo "== $(date -u +%FT%TZ) $(qemu-system-x86_64 --version | head -1)"
echo "qemu: $(tr '\0' ' ' < /proc/$PID/cmdline)"
for i in $(seq 1 40); do g true && break; sleep 3; done
g 'io-vsnd </dev/null >/tmp/vsnd.log 2>&1 & sleep 3; grep -E "selftest|ready|capture" /tmp/vsnd.log'
g 'ls /dev/vsnd/pcm0c' >/dev/null || { echo "FATAL: io-vsnd"; exit 2; }

rm -f /tmp/g3_t0; python3 $T/ramp_feed.py /tmp/fs-pulse/vsndmic --total 300 --marker 25.0 --t0file /tmp/g3_t0 &
FEED=$!
for i in $(seq 1 50); do [ -s /tmp/g3_t0 ] && break; sleep 0.1; done   # the feeder writes its start time once running
T0=$(cat /tmp/g3_t0 2>/dev/null); [ -n "$T0" ] || { echo "FATAL: feeder did not start"; exit 2; }

echo "== recordings (host feed times)"
at 2;  rec first 3
at 23; rec marker 4                       # spans the marker at 25.0 s
d0=$(cf discarded)
at 40; rec idle 3                         # 13 s with no reader before this open
[ $(( $(cf discarded) - d0 )) -gt 500 ] && ok "no reader for 13 s: $(( $(cf discarded) - d0 )) periods recycled, stream kept running" || bad "discarded +$(( $(cf discarded) - d0 ))"
[ "$(cf reader)" = 0 ] && ok "reader detached after close" || bad "reader $(cf reader)"

echo "== slow reader: one open; read 1 s, stall 1 s, read 1 s (overrun control)"
o0=$(cf overruns); s=$(date +%s.%N)
g 'sh -c "dd bs=640 count=50 2>/dev/null; sleep 1; dd bs=640 count=50 2>/dev/null" < /dev/vsnd/pcm0c > /tmp/slow.raw; cat /tmp/slow.raw' > $O/g3_slow.raw
echo "slow $(echo "$s - $T0" | bc) $(echo "$(date +%s.%N) - $T0" | bc)" >> $O/g3_times.txt
[ $(( $(cf overruns) - o0 )) -ge 1 ] && ok "late reader counted as overrun (+$(( $(cf overruns) - o0 )))" || bad "overruns +$(( $(cf overruns) - o0 ))"

echo "== unblock: SIGINT 1 s into one blocking 320000-byte read (10 s of audio; io_read now serves the whole request)"
u0=$(cf unblocks)
g 'time sh -c "dd if=/dev/vsnd/pcm0c of=/dev/null bs=320000 count=1 2>/dev/null & P=\$!; sleep 1; kill -INT \$P; wait \$P; echo exit=\$?"' 2>&1 | tee $O/g3_unblock.txt
REAL=$(awk '/ real /{sub(/s$/,"",$1); print $1}' $O/g3_unblock.txt | head -1)
awk -v r="$REAL" 'BEGIN{ exit !(r+0 > 0.9 && r+0 < 1.5) }' && ok "blocked reader returned within 0.5 s of SIGINT ($REAL s)" || bad "blocked reader took $REAL s"
[ $(( $(cf unblocks) - u0 )) -ge 1 ] && ok "io_unblock reached the capture stream" || bad "io_unblock never called"
g 'dd if=/dev/vsnd/pcm0c of=/dev/null bs=640 count=10 2>/dev/null' && ok "capture reopens after a signalled reader" || bad "capture reopen"

echo "== stats of the main run (before any restart)"
g 'cat /dev/vsnd/stats' | tee $O/g3_main_stats.txt
IRQL=$(grep '^irq' $O/g3_main_stats.txt); CAPL=$(grep '^stream 1 ' $O/g3_main_stats.txt)
field() { echo "$1" | awk -v F="$2" '{for(i=1;i<=NF;i++) if($i==F) print $(i+1)}'; }
[ "$(field "$IRQL" rescues)" = 0 ] && ok "main run: no lost interrupt (rescues 0)" || bad "rescues $(field "$IRQL" rescues)"
[ "$(field "$CAPL" drops)" = 0 ] && ok "main run: capture drops 0" || bad "drops $(field "$CAPL" drops)"
[ "$(field "$CAPL" hiccups)" = 0 ] && ok "main run: capture hiccups 0" || bad "hiccups $(field "$CAPL" hiccups)"
[ "$(field "$CAPL" stalls)" = 0 ] && ok "main run: capture stalls 0" || bad "stalls $(field "$CAPL" stalls)"

echo "== driver restart mid-capture: slay io-vsnd while its capture runs, start a new one, read 3 s"
echo "   (QEMU 8.2 can leave the input silent after this; the driver must recover on its own, no error to the reader)"
g 'slay -f io-vsnd; n=0; while pidin -p io-vsnd 2>/dev/null | grep -q io-vsnd && [ $n -lt 100 ]; do sleep 0.1; n=$((n+1)); done; io-vsnd </dev/null >/tmp/vsnd_restart.log 2>&1 & sleep 3; grep -E "ready" /tmp/vsnd_restart.log'
echo "   QEMU 8.2 misbehaves here (silence, stale bursts, replayed periods: see the time-code observation below)."
echo "   The driver's duty: never hang. It recovers once on silence, and fails with EIO if the silence returns."
t_r0=$(date +%s.%N); rec restart 3; t_r1=$(date +%s.%N)
g 'grep -E "recovery|stall" /tmp/vsnd_restart.log'
echo "   recoveries $(cf recoveries), stalls $(cf stalls), bytes $(stat -c %s $O/g3_restart.raw)"
awk -v a="$t_r0" -v b="$t_r1" 'BEGIN{ exit !(b - a < 12.0) }' && ok "restart: the reader returned (data or EIO) within 12 s, no hang" || bad "restart: reader took too long"
echo "$(cf recoveries)" > $O/g3_restart_recoveries.txt

g 'cat /tmp/vsnd.log /tmp/vsnd_restart.log' > $O/g3_main_driver_log.txt

echo "== failed periods (fault injection), on a fresh boot: io-vsnd -E 25, every 25th RX period fails; 3 s read"
fresh_boot "-E 25"
dr0=$(cf drops); rec drops 3; dr1=$(cf drops)
echo $(( dr1 - dr0 )) > $O/g3_drops_delta.txt
[ $(( dr1 - dr0 )) -ge 3 ] && ok "failed periods counted as drops (+$(( dr1 - dr0 )) during the read)" || bad "drops +$(( dr1 - dr0 ))"

g 'cat /tmp/vsnd.log' > $O/g3_err_driver_log.txt
echo "== starved device (fault injection), on a fresh boot: io-vsnd -R 30, RX notifications stop after 30 periods"
echo "   expected: silence for 1 s, one recovery attempt, then EIO: either the device keeps its buffers and the"
echo "   restart is refused (recoveries 1, stalls 0), or the restart runs and the 5 s watchdog fires (stalls 1)"
fresh_boot "-R 30"
g 'time sh -c "dd if=/dev/vsnd/pcm0c of=/dev/null bs=640 count=500; echo dd-exit=\$?"' 2>&1 | tee $O/g3_stall.txt | grep -E "records|exit|real|error"
if [ "$(cf stalls)" = 1 ]; then ok "starved capture detected: stall watchdog fired (stalls 1)"
elif g 'grep -q "recovery failed" /tmp/vsnd.log'; then ok "starved capture detected: silence, recovery refused (device kept its buffers), EIO"
else bad "starved capture not detected (stalls $(cf stalls), no failed recovery)"; fi
grep -qE "Input/output error|dd-exit=1" $O/g3_stall.txt && ok "reader got EIO instead of hanging" || bad "reader did not get EIO"
SREAL=$(awk '/ real /{sub(/s$/,"",$1); print $1}' $O/g3_stall.txt | head -1)
awk -v r="$SREAL" 'BEGIN{ exit !(r+0 < 10.0) }' && ok "starved reader returned in $SREAL s (bound 10 s: 1 s silence, recovery, at most 5 s watchdog)" || bad "starved reader took $SREAL s"
g 'grep -E "stall|recovery" /tmp/vsnd.log'
[ "$(cf reader)" = 0 ] && ok "reader cleared after the failed stream closed" || bad "reader $(cf reader) after failure"

echo "== stats"; g 'cat /dev/vsnd/stats'
echo "== driver log"; (cat $O/g3_main_driver_log.txt $O/g3_err_driver_log.txt; g 'cat /tmp/vsnd.log') | grep -vE "cap type|queue [0-9]:"
kill $FEED 2>/dev/null
bash $T/vm_stop.sh; bash $T/fs_pulse.sh stop >/dev/null
echo; echo "######## time-code analysis (tools/gate3_check.py)"
python3 $T/gate3_check.py $O || bad "gate3_check.py"
echo; [ $FAILS = 0 ] && echo "GATE 3 SCRIPT: ALL CHECKS PASS" || echo "GATE 3 SCRIPT: $FAILS CHECK(S) FAILED"
exit $FAILS
