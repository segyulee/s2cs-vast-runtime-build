#!/usr/bin/env bash
set -euo pipefail
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fio openssh-client
chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys
touch /tmp/s2cs-probe-ready
