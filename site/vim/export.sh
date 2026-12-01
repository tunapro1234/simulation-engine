#!/bin/sh
# Copies the code of every experiment (at that experiment's commit) and of the dev branch
# into /var/lib/talp-vim/code/<name>/. The browser vim can only see these copies, never the repo.
# Run as root after a new experiment: sh site/vim/export.sh
set -eu
repo=/srv/omega/sim
out=/var/lib/talp-vim
copy() {  # copy <name> <commit>
    rm -rf "$out/code/$1" && mkdir -p "$out/code/$1"
    git -C "$repo" archive "$2" | tar -x -C "$out/code/$1"
}
mkdir -p "$out/code" "$out/etc"
copy dev dev
for f in "$repo"/experiments/*/plan.json "$repo"/deneyler/*/deney.json; do
    [ -e "$f" ] || continue
    copy "$(basename "$(dirname "$f")")" "$(python3 -c 'import json,sys,os; d=os.path.dirname(sys.argv[1]); print(next(json.load(open(os.path.join(d,f)))["commit"] for f in ("result.json","deney.json") if os.path.exists(os.path.join(d,f))))' "$f")"
done
cp "$repo/site/vim/open.sh" "$repo/site/vim/vimrc" "$out/etc/"
chown -R root:root "$out" && chmod -R a+rX,go-w "$out"
