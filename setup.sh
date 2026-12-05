#!/usr/bin/env bash
# macOS / Linux entry point. Finds any Python >= 3.8 and runs the
# cross-platform installer (which handles OS / GPU detection, the right
# PyTorch build, and fetching Python 3.11 via uv if needed).
#   ./setup.sh                 # default: attack + Kokoro, auto-detect GPU
#   ./setup.sh --all           # everything
#   ./setup.sh --help          # all options
set -euo pipefail
cd "$(dirname "$0")"

for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
        exec "$py" install.py "$@"
    fi
done

echo "No Python >= 3.8 found." >&2
echo "  macOS:  xcode-select --install   (provides python3)  or  https://www.python.org/downloads/" >&2
echo "  Linux:  sudo apt install python3 python3-venv   (or your distro's equivalent)" >&2
exit 1
