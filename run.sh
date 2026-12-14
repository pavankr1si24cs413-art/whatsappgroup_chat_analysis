#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN=""
for candidate in \
  ".venv/bin/python" \
  "/opt/homebrew/bin/python3.11" \
  "$(command -v python3.11 || true)" \
  "$(command -v python3 || true)"; do
  if [ -n "$candidate" ] && "$candidate" -c "import starlette, uvicorn, sklearn, pandas, numpy, nltk" 2>/dev/null; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "Could not find a Python environment with required packages."
  echo "Create a virtual environment and install dependencies:"
  echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

PORT="${PORT:-8080}"
echo "Starting ChatPulse — WhatsApp Group Chat NLP Analyzer on http://127.0.0.1:${PORT}"
PYTHONPATH=src "$PYTHON_BIN" -m uvicorn whatsapp_nlp.app:app --host 127.0.0.1 --port "$PORT"
