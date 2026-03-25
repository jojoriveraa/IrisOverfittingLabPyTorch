#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

choose_python() {
    for candidate in python3.12 python3.13 python3.11 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        fi
    done

    echo "No compatible Python interpreter was found." >&2
    return 1
}

PYTHON_BIN="$(choose_python)"

if [[ ! -d "venv" ]]; then
    "$PYTHON_BIN" -m venv venv
fi

export VIRTUAL_ENV="$SCRIPT_DIR/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

echo "Using interpreter: $PYTHON_BIN"
python3 -m pip install -r requirements.txt
python3 train_iris.py
