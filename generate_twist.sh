#!/usr/bin/env bash
set -euo pipefail

DB="data/checkins.db"
THEME="neon_cyberpunk"

# Philadelphia - neon cyberpunk
uv run python animate_twist.py \
  -c "Philadelphia" -C "USA" \
  -t "$THEME" -d 16000 \
  --db "$DB" \
  -o "vids/phl_twist2_${THEME}.mp4" \
  --fps 30 --audio THX.mp3
