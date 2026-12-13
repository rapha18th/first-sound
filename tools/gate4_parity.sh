#!/bin/bash
# Gate 4, part 1: the bit-exact parity test (tests/test_parity.c) run ON QNX for all 64 clips.
# /data on the guest has about 58 MB free and each clip's golden trace is 11.9 MB, so clips go over in batches
# of 2 (ssh cat), run, and are deleted. (Batches of 4, about 49 MB, overflowed /data.) Log: evidence/gate4/parity_qnx.log
P=$(cd "$(dirname "$0")/.." && pwd); T=$P/tools; S=$T/vm_ssh.sh; O=$P/evidence/gate4
mkdir -p $O
g() { bash $S "$@" </dev/null; }
[ "$1" = nobuild ] || { bash $T/qnx_build.sh | head -1; bash $T/mkvm.sh | head -1; }
AUDIO=wav bash $T/vm_boot.sh >/dev/null 2>&1
for i in $(seq 1 40); do g true && break; sleep 3; done
g 'uname -a; ls -l /system/bin/parity; mkdir -p /data/v; df -h /data | tail -1'
: > $O/parity_qnx.log
for b in $(seq 0 2 62); do
  names=""
  for c in $b $((b+1)); do
    for ext in in golden emb ort; do
      bash $S "cat > /data/v/clip$c.$ext" < $P/tests/vectors/clip$c.$ext
    done
    names="$names /data/v/clip$c"
  done
  g "parity $names; rm -f /data/v/*" 2>&1 | tee -a $O/parity_qnx.log | grep -E "PARITY|differ" | head -3
done
echo "== summary"
echo "clip lines: $(grep -c '^/data/v/clip' $O/parity_qnx.log) (want 64)"
echo "no space errors: $(grep -c 'No space' $O/parity_qnx.log) (want 0)"
grep -c "bit-exact 64, elements 5962368, differing 0" $O/parity_qnx.log
grep -c "PARITY PASS" $O/parity_qnx.log
grep -c "PARITY FAIL" $O/parity_qnx.log
bash $T/vm_stop.sh
