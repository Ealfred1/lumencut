#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "Starting LumenCut Local Neural Sidecar on http://127.0.0.1:47291 ..."
(cd "$ROOT/sidecar/neural" && uv run uvicorn server:app --host 127.0.0.1 --port 47291 --log-level warning) &
SIDECAR_PID=$!
trap 'kill $SIDECAR_PID 2>/dev/null || true' EXIT

echo "Launching LumenCut Desktop Studio (Apple Metal + MCP HTTP http://127.0.0.1:47290/mcp)..."
cd "$ROOT"
cargo run -p lumencut-studio
