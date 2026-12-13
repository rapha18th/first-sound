#!/bin/bash
# Boot the First Sound guest headless: virtio-sound-pci, ssh on localhost:2222, console in ~/fsvm/output/console.log
# AUDIO=pa (default): guest output to the host speaker through WSLg PulseAudio.
# AUDIO=wav: guest output to ~/fsvm/output/qemu_out.wav with the mixing engine off, so QEMU passes samples through untouched.
#   QEMU 8.2 then writes the WAV header from audiodev defaults (2 ch, 44100 Hz) and refuses explicit
#   out.frequency/channels/format with the mixer off. The data chunk holds the guest stream as sent (48 kHz mono S16).
cd ~/fsvm || exit 1
grep -E "io-vsnd|nzeved|vsnd-tone|parity|libpci" output/build/*.build | head
ls -l /dev/kvm
bash $P/tools/vm_stop.sh
export PULSE_SERVER=unix:/mnt/wslg/PulseServer
if [ "${AUDIO:-pa}" = local ]; then
  # Capture tests: our private PulseAudio server (tools/fs_pulse.sh). Input is the pipe source "vsndmic",
  # pinned to 16 kHz mono S16 like the driver's capture stream, so nothing resamples on the way in.
  export PULSE_SERVER=unix:/tmp/fs-pulse/native
  # timer-period 2000: at QEMU's default 10 ms the input path runs about 3% slow and Pulse drops 1.3 s every ~40 s
  # (time-code probe tools/gap_probe.sh, 2026-12-10); at 2 ms, 210 s arrive whole.
  if [ "${LOCAL_MIX:-off}" = off ]; then   # QEMU's input mixer off: samples pass from Pulse to the device untouched
    AUDIODEV="-audiodev pa,id=snd0,in.name=vsndmic,out.name=nul,in.mixing-engine=off,timer-period=${QEMU_TIMER:-2000}"
  else
    AUDIODEV="-audiodev pa,id=snd0,in.name=vsndmic,out.name=nul,in.frequency=16000,in.channels=1,in.format=s16"
  fi
elif [ "${AUDIO:-pa}" = wav ]; then
  rm -f output/qemu_out.wav
  AUDIODEV="-audiodev wav,id=snd0,path=$HOME/fsvm/output/qemu_out.wav,out.mixing-engine=off"
else
  # Input mixer off: Pulse converts the mic to the guest's 16 kHz mono itself. QEMU 8.2's input mixing
  # engine adds an exact 6 dB on a mono stream (measured 2026-12-08), which clips loud input.
  AUDIODEV="-audiodev pa,id=snd0,in.mixing-engine=off,timer-period=${QEMU_TIMER:-2000}"   # 2 ms: see the AUDIO=local note
  # Pin QEMU's PulseAudio latency. Unpinned, the server doubles a stream's latency after every underrun,
  # and QEMU's stream underruns each time it resumes after idle: gaps grew 0.4, 0.8, 1.6, 2.4 s (2026-12-08).
  export PULSE_LATENCY_MSEC=${PULSE_LATENCY_MSEC:-40}
  echo "PULSE_LATENCY_MSEC=$PULSE_LATENCY_MSEC"
fi
echo "audio backend: ${AUDIO:-pa}"
KVM="-cpu max"; [ -w /dev/kvm ] && KVM="-enable-kvm -cpu host"
launch() {
  setsid nohup qemu-system-x86_64 $KVM -smp 2 -m 1G -kernel output/ifs.bin \
    -drive file=output/disk-qemu.vmdk,if=ide,id=drv0 \
    -netdev user,id=n0,hostfwd=tcp::2222-:22 -device virtio-net-pci,netdev=n0 \
    -object rng-random,filename=/dev/urandom,id=rng0 -device virtio-rng-pci,rng=rng0 \
    $AUDIODEV -device virtio-sound-pci,audiodev=snd0,streams=2 \
    -pidfile output/qemu.pid -display none -serial file:output/console.log   </dev/null >output/qemu.stderr 2>&1 &
  QPID=$!
}
# QEMU sometimes exits at once when started right after the previous guest stopped (twice on 2026-12-13). Retry once.
launch; sleep 1
if ! kill -0 $QPID 2>/dev/null; then echo "qemu exited at start, retrying"; head -c 500 output/qemu.stderr; sleep 3; launch; sleep 1; fi
kill -0 $QPID 2>/dev/null; echo "qemu exit=$?"; head -c 2000 output/qemu.stderr; sleep 25; tail -30 output/console.log
