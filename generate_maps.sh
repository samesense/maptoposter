#!/usr/bin/env bash
set -euo pipefail

DB="data/checkins.db"

# Philadelphia - midnight blue
uv run python create_map_poster.py -c "Philadelphia" -C "USA" -t midnight_blue -d 12000 --db "$DB"

# New York - noir (centered on midtown for full Manhattan)
uv run python create_map_poster.py -c "New York" -C "USA" -t noir -d 14000 -lat 40.75 -long -73.98 --db "$DB"

# Estes Park - forest (wider radius for mountain venues)
uv run python create_map_poster.py -c "Estes Park" -C "USA" -t forest -d 15000 --db "$DB"

# Newark - emerald
uv run python create_map_poster.py -c "Newark" -C "USA" -t emerald -d 10000 --db "$DB"
