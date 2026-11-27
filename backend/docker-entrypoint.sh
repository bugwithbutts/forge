#!/bin/sh
set -e

python -m database.bootstrap
exec "$@"
