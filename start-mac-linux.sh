#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/ready ]; then
  echo "Setting up Foldwright. This happens once and takes a few minutes..."
  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt && touch .venv/ready || {
    echo "Setup failed. You need Python 3.10 or newer and an internet connection."; exit 1; }
fi
exec .venv/bin/python run.py
