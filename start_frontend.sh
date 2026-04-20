#!/usr/bin/env bash
# NeuroViz — start frontend
# Usage: ./start_frontend.sh

set -e

cd "$(dirname "$0")/frontend"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  NeuroViz Frontend"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ ! -d "node_modules" ]; then
  echo "[setup] Installing npm packages..."
  npm install
fi

echo "[dev] Starting on http://localhost:3000"
echo ""

npm run dev
