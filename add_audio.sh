#!/usr/bin/env bash
set -euo pipefail

# Add audio track to a video, trimming/fading audio to match video length.
# Usage: ./add_audio.sh <video.mp4> <audio.mp3> [output.mp4]

VIDEO="${1:?Usage: $0 <video.mp4> <audio.mp3> [output.mp4]}"
AUDIO="${2:?Usage: $0 <video.mp4> <audio.mp3> [output.mp4]}"
OUTPUT="${3:-${VIDEO%.mp4}_audio.mp4}"

# Get video duration
VDUR=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$VIDEO")
# Fade audio out over last 2 seconds
FADE_START=$(echo "$VDUR - 2" | bc)

echo "Video: $VIDEO (${VDUR}s)"
echo "Audio: $AUDIO"
echo "Audio fade-out at ${FADE_START}s"

ffmpeg -y -i "$VIDEO" -i "$AUDIO" \
  -filter_complex "[1:a]afade=t=out:st=${FADE_START}:d=2[a]" \
  -map 0:v -map "[a]" \
  -c:v copy -c:a aac -b:a 192k \
  -shortest \
  "$OUTPUT"

echo "✓ Saved to $OUTPUT"
