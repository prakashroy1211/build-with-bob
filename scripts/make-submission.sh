#!/usr/bin/env bash
# Builds submission/NammaFlow_Submission.zip: source code, docs and the pitch deck.
set -euo pipefail
cd "$(dirname "$0")/.."
out="submission/NammaFlow_Submission.zip"
rm -f "$out"
npm test --silent > /dev/null
git ls-files -z | xargs -0 zip -q -9 "$out"
# Include an untracked demo video if the team drops one in submission/
for f in submission/*.mp4 submission/*.mov; do [ -e "$f" ] && zip -q -9 "$out" "$f"; done
echo "Created $out ($(du -h "$out" | cut -f1))"
