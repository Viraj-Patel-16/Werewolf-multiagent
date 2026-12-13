#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
exec python scripts/batch.py "${1:-2}"
