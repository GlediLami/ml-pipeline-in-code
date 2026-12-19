#!/usr/bin/env bash
# Build ML-Pipeline-in-Code.pdf from guide.md.
set -euo pipefail
cd "$(dirname "$0")"
pandoc guide.md -s --toc --toc-depth=2 --embed-resources -c style.css -o guide.html
CHROME="${CHROME:-$(command -v chromium || command -v google-chrome || command -v chrome-headless-shell)}"
"$CHROME" --headless --no-sandbox --no-pdf-header-footer \
  --print-to-pdf="$PWD/ML-Pipeline-in-Code.pdf" "file://$PWD/guide.html"
