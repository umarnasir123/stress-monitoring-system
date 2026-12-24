#!/usr/bin/env bash
# NeuroPulse AI (real Stress-Predict dataset) — macOS / Linux launcher
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt

echo "Starting NeuroPulse Dash dashboard at http://127.0.0.1:8050"
echo "Optional: start Ollama with the mistral model for LLM clinical summaries."
echo "If Ollama is offline, the app uses a clearly labelled template fallback."
python app.py
