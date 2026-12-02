#!/bin/sh
# Publishes talp.tunapro.xyz: builds the pages (and the Code tab's file pieces), then sets owner and permissions.
# Run as root after every new experiment: sh site/publish.sh
set -eu
cd /srv/omega/sim
nice -n 19 .venv/bin/python site/build.py
chown -R tunapro:tunapro site
find site/cikti -type f -exec chmod 644 {} +
find site/cikti -type d -exec chmod 755 {} +
