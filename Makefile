# First Sound: build for QNX 8.0 (x86_64 for QEMU, aarch64le for a Raspberry Pi 5) and for the host.
# Source the SDP first:  source ~/qnx800/qnxsdp-env.sh
# SPDX-License-Identifier: Apache-2.0

TARGET ?= x86_64
QCC     = qcc -Vgcc_nto$(TARGET)
CFLAGS  = -O2 -std=gnu99 -Wall -Wextra -D_QNX_SOURCE
OUT     = build/$(TARGET)

NZEVE_SRC = nzeve/nzrt.c nzeve/nz_model.c nzeve/logmel.c nzeve/wav.c nzeve/score.c

all: $(OUT)/io-vsnd $(OUT)/nzeved $(OUT)/parity $(OUT)/vsnd-tone $(OUT)/e2e $(OUT)/nzeve-probe

$(OUT):
	mkdir -p $@

# the virtio-snd driver (resource manager)
$(OUT)/io-vsnd: driver/main.c driver/vsnd.c driver/virtio_pci.c | $(OUT)
	$(QCC) $(CFLAGS) -Idriver $^ -lpci -o $@

# the Nzeve service
$(OUT)/nzeved: nzeve/nzeved.c $(NZEVE_SRC) | $(OUT)
	$(QCC) $(CFLAGS) -Inzeve $^ -lm -o $@

# on-target bit-exact parity test
$(OUT)/parity: tests/test_parity.c nzeve/nz_model.c nzeve/nzrt.c | $(OUT)
	$(QCC) $(CFLAGS) -DNZ_TRACE_ON -Inzeve $^ -lm -o $@

# on-target end-to-end: WAV -> resample -> log-mel -> INT8 network -> enrol/score
$(OUT)/e2e: tests/test_e2e.c $(NZEVE_SRC) | $(OUT)
	$(QCC) $(CFLAGS) -Inzeve $^ -lm -o $@

# /dev/nzeve contract probe
$(OUT)/nzeve-probe: tools/nzeve_probe.c | $(OUT)
	$(QCC) $(CFLAGS) $^ -o $@

# a tone and WAV player for /dev/vsnd/pcm0p
$(OUT)/vsnd-tone: tools/vsnd_tone.c nzeve/wav.c | $(OUT)
	$(QCC) $(CFLAGS) -Inzeve $^ -lm -o $@

# host builds (Linux, for parity and evaluation)
host:
	mkdir -p build/host
	cc -O2 -std=c99 -D_POSIX_C_SOURCE=199309L -DNZ_TRACE_ON -Inzeve tests/test_parity.c nzeve/nz_model.c nzeve/nzrt.c -lm -o build/host/parity
	cc -O2 -std=c99 -Inzeve tests/test_frontend.c nzeve/logmel.c nzeve/wav.c nzeve/nz_model.c nzeve/nzrt.c -lm -o build/host/frontend
	cc -O2 -std=c99 -Inzeve tests/test_score.c nzeve/score.c -lm -o build/host/score

clean:
	rm -rf build

.PHONY: all host clean
