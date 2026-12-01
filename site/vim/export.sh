#!/bin/sh
# Copies the code of every experiment (at that experiment's commit) and of the dev branch
# into /var/lib/talp-vim/code/<name>/. The browser vim can only see these copies, never the repo.
# The commit comes from result.json if it has one, else from experiment.json. Run as root after a new experiment: sh site/vim/export.sh
set -eu
repo=/srv/omega/sim
out=/var/lib/talp-vim
copy() {  # copy <name> <commit>
    rm -rf "$out/code/$1" && mkdir -p "$out/code/$1"
    git -C "$repo" archive "$2" | tar -x -C "$out/code/$1"
}
rm -rf "$out/code"   # start clean so removed or renamed experiments do not linger
mkdir -p "$out/code" "$out/etc"
copy dev dev
for d in "$repo"/experiments/*/; do
    [ -d "$d" ] || continue
    c=$(python3 -c 'import json,os,sys; print(next((c for f in ("result.json","experiment.json") if os.path.exists(p := os.path.join(sys.argv[1], f)) and (c := json.load(open(p)).get("commit"))), ""))' "$d")
    if [ -n "$c" ]; then copy "$(basename "$d")" "$c"; fi
done
cp "$repo/site/vim/open.sh" "$repo/site/vim/vimrc" "$out/etc/"
chown -R root:root "$out" && chmod -R a+rX,go-w "$out"
