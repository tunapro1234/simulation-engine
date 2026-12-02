#!/bin/sh
# Publishes talp.tunapro.xyz: builds the pages and the Code tab's file pieces. Owner and permissions come from the
# folder's default ACLs. Run after every new experiment: sh site/publish.sh
set -eu
cd /srv/omega/sim
nice -n 19 .venv/bin/python site/build.py
