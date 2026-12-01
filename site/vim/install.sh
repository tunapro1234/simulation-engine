#!/bin/sh
# One-time setup, run as root: sandbox user, empty root directory for the sandbox, systemd units.
set -eu
here=$(dirname "$(readlink -f "$0")")
id talp-vim >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin talp-vim
r=/var/lib/talp-vim/root
mkdir -p $r/usr $r/etc/vim $r/etc/alternatives $r/etc/talp-vim $r/code $r/tmp $r/run $r/dev/shm
ln -sfn usr/bin $r/bin; ln -sfn usr/lib $r/lib; ln -sfn usr/lib64 $r/lib64
sh "$here/export.sh"
cp "$here"/talp-vim.service "$here"/talp-vim-proxy.service "$here"/talp-vim-proxy.socket /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now talp-vim.service talp-vim-proxy.socket
