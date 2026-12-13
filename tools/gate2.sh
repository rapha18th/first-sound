#!/bin/bash
# Gate 2: first sound. Two cold boots of the same image.
#  wav: QEMU's wav backend (mixer off) records exactly what the device received; compared byte for byte with what
#       vsnd-tone sent. The same boot runs the lifecycle tests: 1-period and sub-period streams, a signal during a
#       long blocking write, and wrong-direction opens.
#  pa:  the host speaker path (WSLg PulseAudio). The sink monitor is recorded on the host while the guest plays,
#       then a positive control: the writer stalls 300 ms and the driver must count an underrun.
# Every step's result is checked; any failure exits non-zero. tools/gate2_check.py judges the audio.
# Artefacts in evidence/gate2/. Run: wsl -u qnx bash -lc 'sg kvm -c "bash .../tools/gate2.sh"'
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate2
mkdir -p $O
FAILS=0
ok()   { echo "CHECK PASS: $*"; }
bad()  { echo "CHECK FAIL: $*"; FAILS=$((FAILS + 1)); }
need() { "$@" || { echo "FATAL: $* failed"; bash $T/vm_stop.sh; exit 2; }; }
g()    { bash $S "$@" </dev/null; }
# stream 0 field from /dev/vsnd/stats
sf()   { g 'cat /dev/vsnd/stats' | awk -v F="$1" '/^stream 0 /{for(i=1;i<=NF;i++) if($i==F) print $(i+1)}'; }
wait_ssh() { for i in $(seq 1 40); do bash $S true </dev/null && return 0; sleep 3; done; echo "ssh never came up"; return 1; }
start_drv() {
  g 'io-vsnd </dev/null >/tmp/vsnd.log 2>&1 & sleep 3; cat /tmp/vsnd.log' | grep -E "selftest|ready|refus|WARN|failed"
  g 'ls /dev/vsnd/stats' >/dev/null 2>&1 || { echo "FATAL: io-vsnd did not come up"; return 1; }
}

bash $T/vm_stop.sh
B=$(bash $T/qnx_build.sh | head -1); echo "$B"; echo "$B" | grep -q "exit=0; warnings=0" || { echo "FATAL: build"; exit 2; }
M=$(bash $T/mkvm.sh | head -1); echo "$M"; echo "$M" | grep -q "exit=0" || { echo "FATAL: image"; exit 2; }
echo "== $(date -u +%FT%TZ) $(qemu-system-x86_64 --version | head -1)"

for MODE in wav pa; do
  echo; echo "######## backend: $MODE"
  AUDIO=$MODE bash $T/vm_boot.sh >/dev/null 2>&1
  PID=$(pgrep -f "qemu-system-x86_64.*output/ifs.bin" | head -1)
  [ -n "$PID" ] || { echo "FATAL: qemu did not start"; exit 2; }
  echo "qemu: $(tr '\0' ' ' < /proc/$PID/cmdline)"
  need wait_ssh
  need start_drv

  if [ $MODE = pa ]; then
    export PULSE_SERVER=unix:/mnt/wslg/PulseServer
    SINK=$(pactl get-default-sink); echo "host sink: $SINK"
    parec -d "$SINK.monitor" --format=s16le --rate=48000 --channels=1 --raw > $O/pa_monitor.raw &
    REC=$!; sleep 1
  fi
  echo "== tone: 440 Hz, 3.005 s (not a whole number of 20 ms periods), written in 1000-byte chunks"
  g 'vsnd-tone -f 440 -s 3.005 -c 1000 -o /tmp/sent.raw' || bad "vsnd-tone exit status ($MODE)"
  g 'cat /tmp/sent.raw' > $O/${MODE}_sent.raw
  [ "$(stat -c %s $O/${MODE}_sent.raw)" = 288480 ] && ok "sent PCM copied ($MODE)" || bad "sent PCM size ($MODE)"
  [ "$(sf underruns)" = 0 ] && ok "no underrun on a fed stream ($MODE)" || bad "underruns $(sf underruns) ($MODE)"
  [ "$(sf eos)" = 1 ] && ok "one end of stream ($MODE)" || bad "eos $(sf eos) ($MODE)"
  [ "$(sf pad_bytes)" = 1440 ] && ok "tail padded 1440 bytes ($MODE)" || bad "pad_bytes $(sf pad_bytes) ($MODE)"

  if [ $MODE = wav ]; then
    echo "== lifecycle: one whole period (20 ms)"
    p0=$(sf periods); e0=$(sf eos); u0=$(sf underruns); s0=$(sf starts)
    g 'vsnd-tone -f 440 -s 0.02 -c 1920' | head -2
    [ $(( $(sf periods) - p0 )) = 1 ] && [ $(( $(sf eos) - e0 )) = 1 ] && [ $(( $(sf underruns) - u0 )) = 0 ] && [ $(( $(sf starts) - s0 )) = 1 ] \
      && ok "1-period stream: periods +1, eos +1, underruns +0, starts +1" \
      || bad "1-period stream: periods +$(( $(sf periods) - p0 )) eos +$(( $(sf eos) - e0 )) underruns +$(( $(sf underruns) - u0 )) starts +$(( $(sf starts) - s0 ))"
    echo "== lifecycle: half a period (10 ms), START only at close"
    p0=$(sf periods); e0=$(sf eos); d0=$(sf pad_bytes); s0=$(sf starts)
    g 'vsnd-tone -f 440 -s 0.01 -c 960' | head -2
    [ $(( $(sf periods) - p0 )) = 1 ] && [ $(( $(sf eos) - e0 )) = 1 ] && [ $(( $(sf pad_bytes) - d0 )) = 960 ] && [ $(( $(sf starts) - s0 )) = 1 ] \
      && ok "sub-period stream: periods +1, eos +1, pad +960, starts +1" \
      || bad "sub-period stream: periods +$(( $(sf periods) - p0 )) eos +$(( $(sf eos) - e0 )) pad +$(( $(sf pad_bytes) - d0 )) starts +$(( $(sf starts) - s0 ))"
    echo "== direction: root opens in the wrong direction must fail"
    g 'cat /dev/vsnd/pcm0p >/dev/null 2>/tmp/e1; echo rc=$?; cat /tmp/e1'
    g 'cat /dev/vsnd/pcm0p >/dev/null 2>&1' && bad "read open of pcm0p succeeded" || ok "read open of pcm0p refused"
    g 'echo x > /dev/vsnd/pcm0c' 2>/dev/null && bad "write open of pcm0c succeeded" || ok "write open of pcm0c refused"
    g 'echo x > /dev/vsnd/stats' 2>/dev/null && bad "write open of stats succeeded" || ok "write open of stats refused"
  fi

  if [ $MODE = pa ]; then
    sleep 1; kill $REC; wait $REC 2>/dev/null; ls -l $O/pa_monitor.raw
    echo "== positive control: 1 s tone, writer stalls 300 ms halfway; expect underruns +1 and a gap on the monitor"
    u0=$(sf underruns)
    parec -d "$SINK.monitor" --format=s16le --rate=48000 --channels=1 --raw > $O/pa_stall_monitor.raw &
    REC=$!; sleep 1
    g 'vsnd-tone -f 440 -s 1 -c 1000 -g 300' | grep -E "stalled|wrote"
    sleep 1; kill $REC; wait $REC 2>/dev/null; ls -l $O/pa_stall_monitor.raw
    [ $(( $(sf underruns) - u0 )) = 1 ] && ok "stall counted as exactly one underrun" || bad "stall: underruns +$(( $(sf underruns) - u0 ))"
    echo "== unblock (real-time backend): SIGINT 1 s into one blocking 288000-byte write (3 s of audio)"
    k0=$(sf unblocks)
    g 'time sh -c "vsnd-tone -f 440 -s 3 -c 288000 -i & P=\$!; sleep 1; kill -INT \$P; wait \$P; echo exit=\$?"' 2>&1 | tee $O/unblock.txt
    REAL=$(awk '/ real /{sub(/s$/,"",$1); print $1}' $O/unblock.txt | head -1)   # QNX time prints "1.10s real"
    echo "real: $REAL"
    awk -v r="$REAL" 'BEGIN{ exit !(r+0 > 0.9 && r+0 < 1.5) }' \
      && ok "signalled writer returned within 0.5 s of SIGINT (unhandled, it would stay about 1.9 s more)" \
      || bad "signalled writer took $REAL"
    grep -Eq "SIGINT: write\(288000\) returned [1-9][0-9]*$" $O/unblock.txt && ok "interrupted write() returned a partial count (one reply, from our worker)" || bad "interrupted write() did not return a partial count"
    [ $(( $(sf unblocks) - k0 )) -ge 1 ] && ok "io_unblock reached the stream (unblocks +$(( $(sf unblocks) - k0 )))" || bad "io_unblock never called"
    g 'vsnd-tone -f 440 -s 0.04 -c 1920 >/dev/null' && ok "playback reopens after a signalled writer" || bad "reopen after signal"
    echo "== stalled device (fault injection): restart io-vsnd with -F 20; the device stops seeing audio after 20 periods"
    g 'slay -f io-vsnd; n=0; while pidin -p io-vsnd 2>/dev/null | grep -q io-vsnd && [ $n -lt 100 ]; do sleep 0.1; n=$((n+1)); done; io-vsnd -F 20 </dev/null >/tmp/vsnd_fault.log 2>&1 & sleep 3; grep -E "TEST FAULT|ready" /tmp/vsnd_fault.log'
    g 'time sh -c "vsnd-tone -f 440 -s 3 -c 1920; echo vsnd-tone-exit=\$?"' 2>&1 | tee $O/stall_fault.txt | grep -E "write|exit=|real|wall"
    [ "$(sf stalls)" = 1 ] && ok "stalled device detected as exactly one stall" || bad "stalls $(sf stalls)"
    grep -q "vsnd-tone-exit=1" $O/stall_fault.txt && grep -q "write: Input/output error" $O/stall_fault.txt \
      && ok "writer got EIO instead of hanging" || bad "writer did not get EIO"
    SREAL=$(awk '/ real /{sub(/s$/,"",$1); print $1}' $O/stall_fault.txt | head -1)
    awk -v r="$SREAL" 'BEGIN{ exit !(r+0 < 7.0) }' && ok "stalled stream returned to the client in $SREAL s" || bad "stalled stream took $SREAL s"
    g 'grep -E "stall|did not drain|still with the device" /tmp/vsnd_fault.log'
    echo "== restart guard: the device still holds the periods it was never notified about; a reopen must be refused"
    g 'vsnd-tone -f 440 -s 0.04 -c 1920 >/dev/null 2>&1; echo reopen-exit=$?' | tee -a $O/stall_fault.txt
    grep -q "reopen-exit=1" $O/stall_fault.txt && g 'grep -q "refusing to restart" /tmp/vsnd_fault.log'       && ok "restart refused while the device holds periods (no DMA reuse)" || bad "restart guard did not hold"
  fi
  echo "== stats ($MODE)"; g 'cat /dev/vsnd/stats'
  echo "== driver log ($MODE)"; g 'cat /tmp/vsnd.log' | grep -vE "cap type|queue [0-9]:"
  bash $T/vm_stop.sh
  if [ $MODE = wav ]; then cp ~/fsvm/output/qemu_out.wav $O/wav_device.wav && ok "device wav saved" || bad "device wav missing"; fi
done

echo; echo "######## audio analysis (tools/gate2_check.py)"
python3 $T/gate2_check.py || bad "gate2_check.py"
echo; [ $FAILS = 0 ] && echo "GATE 2 SCRIPT: ALL CHECKS PASS" || echo "GATE 2 SCRIPT: $FAILS CHECK(S) FAILED"
exit $FAILS
