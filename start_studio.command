#!/bin/bash
cd "$(dirname "$0")"
PORT=8768
echo "=============================================="
echo "  PS2 Fashion & UV Studio v2.0 (beUI Edition)"
echo "  http://localhost:$PORT"
echo "  Tekan Ctrl+C untuk berhenti"
echo "=============================================="
(sleep 1.2 && open "http://localhost:$PORT") &
if [ -d "node_modules" ]; then
  npm run dev
else
  python3 -m http.server "$PORT" --directory dist
fi
