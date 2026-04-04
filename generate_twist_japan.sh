#!/usr/bin/env bash
set -euo pipefail

CHECKINS="data/checkins.csv"
VENUES="data/venues.csv"
THEME="japanese_ink"

# Philadelphia - neon cyberpunk
uv run python animate_twist.py \
  -c "Philadelphia" -C "USA" \
  -t "$THEME" -d 12000 \
  --checkins "$CHECKINS" --venues "$VENUES" \
  -o "vids/phl_twist_trails_${THEME}.mp4" \
  --fps 30 --audio THX.mp3 --trails
