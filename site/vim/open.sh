#!/bin/sh
# Runs inside the sandbox, once per browser connection (started by ttyd).
# Opens one experiment's code snapshot in read-only vim with the file tree on the left.
# $1 comes from the page URL (?arg=<experiment>), so it is checked before use.
name=${1:-dev}
case "$name" in *[!a-z0-9-]*|"") name=dev ;; esac
cd "/code/$name" 2>/dev/null || cd /code/dev || exit 1
exec vim -R -n -u /etc/talp-vim/vimrc README.md
