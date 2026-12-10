#!/bin/bash
# Double-click this file (macOS) to start the Northstar Guarded RAG web app.
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (Python package manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -f .env ] || cp .env.example .env
echo "Preparing environment (first run downloads dependencies, ~1-3 min)..."
uv sync --quiet
echo "Starting at http://127.0.0.1:8765  (close this window to stop)"
uv run python -m northstar_rag serve
