#!/bin/bash
# Kill io-vsnd mid-capture, again and again, and prove the guest survives. Private Pulse server and time-code
# feed, so QEMU always has audio to write. Each cycle: start io-vsnd, start a capture read, kill the driver
# (alternating SIGTERM and SIGKILL) while the device is capturing, let QEMU run 3 s, then check the guest
# answers, the kernel logged no fault, and the next io-vsnd comes up. Usage: kill_torture.sh [cycles]
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate3
g() { bash $S "$@" </dev/null; }
N=${1:-6}; FAILS=0
bash $T/vm_stop.sh
bash $T/fs_pulse.sh start >/dev/null || exit 2
[ "$2" = nobuild ] || { bash $T/qnx_build.sh | head -1; bash $T/mkvm.sh | head -1; }
AUDIO=local LOCAL_MIX=off bash $T/vm_boot.sh >/dev/null 2>&1
for i in $(seq 1 40); do g true && break; sleep 3; done
rm -f /tmp/kt_t0; python3 $T/ramp_feed.py /tmp/fs-pulse/vsndmic --total $(( N * 20 + 60 )) --t0file /tmp/kt_t0 &
FEED=$!
for c in $(seq 1 $N); do
  sig=TERM; [ $((c % 2)) = 0 ] && sig=KILL; [ -n "$ONLYKILL" ] && sig=KILL
  g "io-vsnd $DRVOPT </dev/null >/tmp/kt.log 2>&1 & sleep 3; "'dd if=/dev/vsnd/pcm0c of=/dev/null bs=640 count=500 2>/dev/null & sleep 1.5; '"slay -s $sig -f io-vsnd >/dev/null; sleep 3; grep -E 'reclaimed|recovery|stall' /tmp/kt.log"
  if g 'echo alive' | grep -q alive; then
    if grep -qE "Shutdown\[|procmgr_termer" ~/fsvm/output/console.log; then echo "cycle $c ($sig): KERNEL FAULT logged"; FAILS=$((FAILS+1)); break
    else echo "cycle $c ($sig): guest alive, no kernel fault"; fi
  else
    echo "cycle $c ($sig): GUEST DOWN"; FAILS=$((FAILS+1)); tail -12 ~/fsvm/output/console.log; break
  fi
done
echo "== final: a fresh io-vsnd after $N kills; 2 s capture"
g 'io-vsnd </dev/null >/tmp/kt.log 2>&1 & sleep 3; grep -E "reclaimed|ready" /tmp/kt.log; dd if=/dev/vsnd/pcm0c of=/dev/null bs=640 count=100 2>&1 | tail -1; cat /dev/vsnd/stats | grep "^stream 1" | grep -oE "periods [0-9]+|recoveries [0-9]+|stalls [0-9]+"'
kill $FEED 2>/dev/null; bash $T/vm_stop.sh; bash $T/fs_pulse.sh stop >/dev/null
[ $FAILS = 0 ] && echo "KILL TORTURE: PASS ($N kills mid-capture)" || echo "KILL TORTURE: FAIL"
exit $FAILS
