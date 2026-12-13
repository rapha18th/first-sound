#!/bin/bash
# A private PulseAudio server for deterministic capture tests, independent of WSLg's audio server.
#   start: server on unix:/tmp/fs-pulse/native with a null sink "nul" and a pipe source "vsndmic"
#          (16 kHz mono S16, fed through the FIFO /tmp/fs-pulse/vsndmic).
#   stop:  kill it.
D=/tmp/fs-pulse
case "$1" in
start)
  pkill -u "$USER" -x pulseaudio 2>/dev/null; sleep 0.5
  rm -rf $D; mkdir -p $D
  # --system=no, no autospawn, no default config: only the modules named here.
  pulseaudio -n --daemonize=yes --exit-idle-time=-1 --use-pid-file=no --log-target=file:$D/pulse.log \
    -L "module-native-protocol-unix socket=$D/native auth-anonymous=1" \
    -L "module-null-sink sink_name=nul rate=48000 channels=1" \
    -L "module-pipe-source source_name=vsndmic file=$D/vsndmic format=s16le rate=16000 channels=1" \
    -L "module-always-sink"
  for i in $(seq 1 20); do [ -S $D/native ] && break; sleep 0.25; done
  PULSE_SERVER=unix:$D/native pactl list short sources | grep -E "vsndmic" || { echo "fs_pulse: vsndmic missing"; cat $D/pulse.log; exit 1; }
  echo "fs_pulse: up on unix:$D/native"
  ;;
stop)
  pkill -u "$USER" -x pulseaudio 2>/dev/null; echo "fs_pulse: stopped"
  ;;
esac
