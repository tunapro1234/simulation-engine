#!/bin/sh
# Copies the code of every experiment (at that experiment's commit) and of the dev branch
# into /var/lib/talp-vim/code/<name>/. The browser vim can only see these copies, never the repo.
# The commit comes from result.json; experiments not run yet have none and open the dev copy (see open.sh).
# Run by site/publish.sh after every site build (as root).
set -eu
repo=/srv/omega/sim
out=/var/lib/talp-vim
copy() {  # copy <name> <commit>
    rm -rf "$out/code/$1" && mkdir -p "$out/code/$1"
    git -C "$repo" archive "$2" | tar -x -C "$out/code/$1"
}
mkdir -p "$out/code" "$out/etc"
# Start clean so removed or renamed experiments do not linger. Empty the folder, never delete it:
# the running vim service has this folder mounted, and a re-created folder would look empty to it.
find "$out/code" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
copy dev dev
for d in "$repo"/experiments/*/; do
    [ -d "$d" ] || continue
    [ -f "$d/result.json" ] || continue
    commit=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("commit", ""))' "$d/result.json")
    if [ -n "$commit" ]; then copy "$(basename "$d")" "$commit"; fi
done
cp "$repo/site/vim/open.sh" "$repo/site/vim/vimrc" "$out/etc/"
chown -R root:root "$out" && chmod -R a+rX,go-w "$out"
