#!/usr/bin/env bash
# NeuroViz — start backend
# Usage: ./start_backend.sh [--4bit] [--hf-token YOUR_TOKEN]

set -e

cd "$(dirname "$0")"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  NeuroViz Backend"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Install deps if needed
if [ ! -d ".venv" ]; then
  echo "[setup] Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "[setup] Installing Python dependencies..."
pip install -q -r backend/requirements.txt

echo "[server] Starting on http://localhost:8000"
echo "[server] API docs: http://localhost:8000/docs"
echo ""

python -m backend.main
