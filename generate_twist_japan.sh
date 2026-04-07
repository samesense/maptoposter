#!/usr/bin/env bash
set -euo pipefail

DB="data/checkins.db"
THEME="japanese_ink"

# Philadelphia - neon cyberpunk
uv run python animate_twist.py \
  -c "Philadelphia" -C "USA" \
  -t "$THEME" -d 12000 \
  --db "$DB" \
  -o "vids/phl_twist_trails_${THEME}.mp4" \
  --fps 30 --audio THX.mp3 --trails
