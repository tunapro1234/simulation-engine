# Browser vim (talp.tunapro.xyz/vim/)

Real vim in the browser for the Code tab: read-only, file tree on the left, one experiment's code at that experiment's commit.

How it is kept safe (Tuna: "nobody may get write access to the server"):

- vim runs as its own unprivileged user (`talp-vim`) inside a systemd sandbox whose root is an empty folder. It can see `/usr`, vim's config and the exported code copies, nothing else: not the repo, not `/srv`, not `/home`.
- Everything is mounted read-only. The only writable place is a 16 MB in-memory `/tmp` that disappears with the service.
- No network: the sandbox has a private loopback only. The single way in is `127.0.0.1:3130` (registered in /srv/docs/ports.md), which nginx proxies `/vim/` to behind basic auth (`/etc/nginx/.htpasswd-talp-vim`, created by Tuna).
- Limits: 512 MB memory, 64 processes, one CPU, 3 sessions at a time; an idle session closes after 30 minutes.
- So a shell opened from vim (`:!sh`) is still inside the same box.

Files: `talp-vim.service` (ttyd + sandbox), `talp-vim-proxy.socket` and `talp-vim-proxy.service` (the door), `open.sh` (runs per connection, checks the experiment name), `vimrc`, `export.sh` (copies each experiment's code; run by `site/publish.sh` after every site build), `install.sh` (one-time setup).

Check: `systemd-analyze security talp-vim.service`; from inside vim, `:!touch /code/x` must fail.
