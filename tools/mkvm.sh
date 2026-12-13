#!/bin/bash
# Build the First Sound QEMU x86_64 guest with mkqnximage in ~/fsvm.
# Our binaries go into /system/bin. Log: build/mkvm.log
source ~/qnx800/qnxsdp-env.sh >/dev/null
P=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p ~/fsvm/local/snippets && cd ~/fsvm || exit 1
cat > local/snippets/system_files.custom <<EOT
[perms=755] bin/io-vsnd=$P/build/x86_64/io-vsnd
[perms=755] bin/nzeved=$P/build/x86_64/nzeved
[perms=755] bin/parity=$P/build/x86_64/parity
[perms=755] bin/vsnd-tone=$P/build/x86_64/vsnd-tone
[perms=755] bin/e2e=$P/build/x86_64/e2e
[perms=755] bin/nzeve-probe=$P/build/x86_64/nzeve-probe
EOT
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519
mkqnximage --noprompt --type=qemu --arch=x86_64 --graphics=no --ssh-ident=$HOME/.ssh/id_ed25519.pub \
  --hostname=firstsound --ip=dhcp --ram=1G --build "$@" > $P/build/mkvm.log 2>&1
rc=$?; echo "mkqnximage exit=$rc"; tail -15 $P/build/mkvm.log; ls -la output 2>/dev/null
