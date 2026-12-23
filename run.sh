#!/usr/bin/env bash
# Launch FINGERFRAME on macOS or Linux, creating the virtualenv on first run.
# Any arguments are passed through, e.g.  ./run.sh --theme 3 --shape lens
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
READY=.venv/.fingerframe-ready     # written only once every library is in

works() { [ -x "$PY" ] && "$PY" -c "import cv2, mediapipe, numpy" >/dev/null 2>&1; }

if [ ! -e "$READY" ]; then
  if ! works; then
    echo "first run: creating .venv and installing dependencies"
    trap 'echo; echo "Setup did not finish. Fix the problem above and run ./run.sh again."' EXIT
    rm -rf .venv                   # whatever an interrupted install left behind
    # MediaPipe has no wheels for 3.13+ yet, so pin to 3.12 where we can.
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 .venv
      VIRTUAL_ENV=.venv uv pip install -r requirements.txt
    else
      BOOT=$(command -v python3.12 || command -v python3)
      "$BOOT" -m venv .venv
      "$PY" -m pip install --quiet --upgrade pip
      "$PY" -m pip install -r requirements.txt
    fi
    trap - EXIT
    echo
  fi
  touch "$READY"
fi

exec "$PY" fingerframe.py "$@"
