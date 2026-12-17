#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .local/bin/python ] && [ -f .local/qwen/model.safetensors ]; then
    PY=.local/bin/python
else
    PY=.venv/bin/python
    if [ ! -x "$PY" ]; then
        python3 -m venv .venv
        "$PY" -m pip install -r requirements.txt
    fi
fi
case "${1:-serve}" in
    serve) exec "$PY" -m uvicorn app:app --host 127.0.0.1 --port "${PORT:-8000}" ;;
    eval) shift; exec "$PY" evaluate.py "$@" ;;
    test) exec "$PY" -m unittest discover -s tests -v ;;
    *) echo "Use ./run.sh [serve|test|eval]" >&2; exit 2 ;;
esac
