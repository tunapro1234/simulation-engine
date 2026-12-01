#!/bin/sh
# Publishes talp.tunapro.xyz: builds the pages, then exports each finished experiment's code (at its commit) for the
# vim Code tab; unfinished experiments open the dev copy. Run as root after every new experiment: sh site/publish.sh
set -eu
cd /srv/omega/sim
nice -n 19 .venv/bin/python site/build.py
chown -R tunapro:tunapro site && find site/cikti -type f -exec chmod 644 {} + && find site/cikti -type d -exec chmod 755 {} +
sh site/vim/export.sh
