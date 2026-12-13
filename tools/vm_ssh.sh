#!/bin/bash
# Run a command on the guest as root: tools/vm_ssh.sh 'cmd'
exec ssh -q -p 2222 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -i ~/.ssh/id_ed25519 root@localhost "$@"
