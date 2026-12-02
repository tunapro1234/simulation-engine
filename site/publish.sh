#!/bin/sh
# Publishes talp.tunapro.xyz: builds the pages and the Code tab's file pieces. Owner and permissions come from the
# folder's default ACLs. Run after every new experiment: sh site/publish.sh
# Two publishes wait for each other (flock on site/.publish.lock; inside sim because each agent box has its own /tmp).
set -eu
cd /srv/omega/sim
exec flock site/.publish.lock nice -n 19 .venv/bin/python site/build.py
