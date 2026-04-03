#!/usr/bin/env python3
"""
Animate checkins over time on a map poster.

Generates a base map, then overlays venue dots that grow in size
as checkin counts accumulate month by month. Outputs MP4 or GIF.
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
from matplotlib.font_manager import FontProperties
from PIL import Image
from shapely.geometry import Point

import create_map_poster
from create_map_poster import (
    CACHE_DIR,
    FILE_ENCODING,
    FONTS,
    THEMES_DIR,
    create_gradient_fade,
    fetch_features,
    fetch_graph,
    get_crop_limits,
    get_coordinates,
    get_edge_colors_by_type,
    get_edge_widths_by_type,
    is_latin_script,
    load_fonts,
    load_theme,
)

# Target resolution for Reels (9:16)
REEL_WIDTH = 1080
REEL_HEIGHT = 1920


def load_checkin_data(checkins_path, venues_path):
    """
    Join checkins with venues to get timestamped lat/lon points.

    Returns list of (datetime, venue_id, lat, lon, venue_name) sorted by date.
    """
    venues = {}
    with open(venues_path, "r", encoding=FILE_ENCODING) as f:
        for row in csv.DictReader(f):
            try:
                vid = row["id"]
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                name = row.get("name", "")
                venues[vid] = (lat, lon, name)
            except (ValueError, KeyError):
                continue

    checkins = []
    with open(checkins_path, "r", encoding=FILE_ENCODING) as f:
        for row in csv.DictReader(f):
            vid = row.get("venue", "")
            if vid not in venues:
                continue
            created = row.get("created", "")
            if not created:
                continue
            try:
                dt = datetime.fromisoformat(created)
            except ValueError:
                continue
            lat, lon, name = venues[vid]
            checkins.append((dt, vid, lat, lon, name))

    checkins.sort(key=lambda x: x[0])
    print(f"✓ Loaded {len(checkins)} checkins matched to {len(venues)} venues")
    return checkins


def build_monthly_cumulative(checkins):
    """
    Build cumulative checkin counts per venue, keyed by (year, month).

    Returns:
        months: sorted list of (year, month) tuples
        cumulative: dict of {(year, month): {venue_id: (count, lat, lon, name)}}
        monthly_totals: dict of {(year, month): cumulative total checkins}
    """
    monthly = defaultdict(lambda: defaultdict(int))
    venue_info = {}

    for dt, vid, lat, lon, name in checkins:
        key = (dt.year, dt.month)
        monthly[key][vid] += 1
        venue_info[vid] = (lat, lon, name)

    months = sorted(monthly.keys())
    cumulative = {}
    running = defaultdict(int)
    monthly_totals = {}
    running_total = 0

    for month in months:
        for vid, count in monthly[month].items():
            running[vid] += count
            running_total += count
        cumulative[month] = {
            vid: (cnt, *venue_info[vid]) for vid, cnt in running.items()
        }
        monthly_totals[month] = running_total

    return months, cumulative, monthly_totals


def render_base_map(theme, city, country, point, dist, width, height, display_city, display_country, fonts):
    """
    Render the base map (roads, water, parks, text) and return the figure, axes,
    crop limits, and CRS for overlaying venue dots.
    """
    compensated_dist = dist * (max(height, width) / min(height, width)) / 4

    g = fetch_graph(point, compensated_dist)
    if g is None:
        raise RuntimeError("Failed to retrieve street network data.")

    water = fetch_features(point, compensated_dist,
                           tags={"natural": ["water", "bay", "strait"], "waterway": "riverbank"},
                           name="water")
    parks = fetch_features(point, compensated_dist,
                           tags={"leisure": "park", "landuse": "grass"},
                           name="parks")

    fig, ax = plt.subplots(figsize=(width, height), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    ax.set_position((0.0, 0.0, 1.0, 1.0))

    g_proj = ox.project_graph(g)

    if water is not None and not water.empty:
        water_polys = water[water.geometry.type.isin(["Polygon", "MultiPolygon"])]
        if not water_polys.empty:
            try:
                water_polys = ox.projection.project_gdf(water_polys)
            except Exception:
                water_polys = water_polys.to_crs(g_proj.graph['crs'])
            water_polys.plot(ax=ax, facecolor=theme['water'], edgecolor='none', zorder=0.5)

    if parks is not None and not parks.empty:
        parks_polys = parks[parks.geometry.type.isin(["Polygon", "MultiPolygon"])]
        if not parks_polys.empty:
            try:
                parks_polys = ox.projection.project_gdf(parks_polys)
            except Exception:
                parks_polys = parks_polys.to_crs(g_proj.graph['crs'])
            parks_polys.plot(ax=ax, facecolor=theme['parks'], edgecolor='none', zorder=0.8)

    edge_colors = get_edge_colors_by_type(g_proj)
    edge_widths = get_edge_widths_by_type(g_proj)

    crop_xlim, crop_ylim = get_crop_limits(g_proj, point, fig, compensated_dist)

    ox.plot_graph(g_proj, ax=ax, bgcolor=theme['bg'],
                  node_size=0, edge_color=edge_colors, edge_linewidth=edge_widths,
                  show=False, close=False)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(crop_xlim)
    ax.set_ylim(crop_ylim)

    crs = g_proj.graph["crs"]

    return fig, ax, crop_xlim, crop_ylim, crs


def add_text_and_gradients(ax, theme, point, display_city, display_country, width, height, fonts):
    """Add gradient fades and static text labels (city, country, divider) to the map."""
    create_gradient_fade(ax, theme['gradient_color'], location='bottom', zorder=10)
    create_gradient_fade(ax, theme['gradient_color'], location='top', zorder=10)

    scale_factor = min(height, width) / 12.0
    active_fonts = fonts or FONTS

    base_main = 60
    base_sub = 22

    if is_latin_script(display_city):
        spaced_city = "  ".join(list(display_city.upper()))
    else:
        spaced_city = display_city

    base_adjusted_main = base_main * scale_factor
    city_char_count = len(display_city)
    if city_char_count > 10:
        length_factor = 10 / city_char_count
        adjusted_font_size = max(base_adjusted_main * length_factor, 10 * scale_factor)
    else:
        adjusted_font_size = base_adjusted_main

    if active_fonts:
        font_main = FontProperties(fname=active_fonts["bold"], size=adjusted_font_size)
        font_sub = FontProperties(fname=active_fonts["light"], size=base_sub * scale_factor)
    else:
        font_main = FontProperties(family="monospace", weight="bold", size=adjusted_font_size)
        font_sub = FontProperties(family="monospace", weight="normal", size=base_sub * scale_factor)

    ax.text(0.5, 0.14, spaced_city, transform=ax.transAxes,
            color=theme["text"], ha="center", fontproperties=font_main, zorder=11)

    # Country label slot left empty — used for dynamic month label in overlay

    ax.plot([0.4, 0.6], [0.125, 0.125], transform=ax.transAxes,
            color=theme["text"], linewidth=1 * scale_factor, zorder=11)


def fig_to_image(fig, target_size=None):
    """Render a matplotlib figure to a PIL Image at target pixel size."""
    buf = BytesIO()
    # Use higher DPI for crisp output
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.05)
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    if target_size:
        img = img.resize(target_size, Image.LANCZOS)
    return img


def frames_to_mp4(frames, output_path, fps=10, hold_last=3):
    """
    Write frames to MP4 using ffmpeg.

    Args:
        frames: list of PIL Images (RGB)
        output_path: path for output .mp4
        fps: frames per second
        hold_last: seconds to hold the final frame
    """
    # Add repeated final frame for hold
    hold_frames = int(fps * hold_last)
    last = frames[-1]
    frames = frames + [last] * hold_frames

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write frames as numbered PNGs
        print(f"Writing {len(frames)} frames to temp directory...")
        for i, frame in enumerate(frames):
            frame.save(os.path.join(tmpdir, f"frame_{i:05d}.png"))

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(tmpdir, "frame_%05d.png"),
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg error: {result.stderr}")
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Animate checkins over time on a map poster")
    parser.add_argument("--city", "-c", required=True, help="City name")
    parser.add_argument("--country", "-C", required=True, help="Country name")
    parser.add_argument("--checkins", required=True, help="Path to checkins CSV")
    parser.add_argument("--venues", required=True, help="Path to venues CSV")
    parser.add_argument("--theme", "-t", default="noir", help="Theme name (default: noir)")
    parser.add_argument("--distance", "-d", type=int, default=12000, help="Map radius in meters")
    parser.add_argument("--latitude", "-lat", type=float, help="Override latitude")
    parser.add_argument("--longitude", "-long", type=float, help="Override longitude")
    parser.add_argument("--output", "-o", default="posters/checkins_animation.mp4", help="Output file (.mp4 or .gif)")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second for MP4 (default: 10)")
    parser.add_argument("--hold-last", type=int, default=3, help="Seconds to hold final frame (default: 3)")
    parser.add_argument("--frame-duration", type=int, default=100, help="Duration per frame in ms for GIF (default: 100)")
    parser.add_argument("--font-family", type=str, help="Google Fonts family name")
    args = parser.parse_args()

    # Use 9:16 aspect ratio for Reels
    width = 9.0
    height = 16.0

    theme = load_theme(args.theme)
    create_map_poster.THEME = theme

    custom_fonts = None
    if args.font_family:
        custom_fonts = load_fonts(args.font_family)

    if args.latitude and args.longitude:
        point = (args.latitude, args.longitude)
    else:
        point = get_coordinates(args.city, args.country)

    display_city = args.city
    display_country = args.country

    # Load and process checkin data
    checkins = load_checkin_data(args.checkins, args.venues)
    if not checkins:
        print("No checkins matched to venues.")
        sys.exit(1)

    months, cumulative, monthly_totals = build_monthly_cumulative(checkins)
    print(f"✓ {len(months)} months of data: {months[0][0]}/{months[0][1]:02d} - {months[-1][0]}/{months[-1][1]:02d}")

    # Render base map
    print("Rendering base map...")
    fig, ax, crop_xlim, crop_ylim, crs = render_base_map(
        theme, args.city, args.country, point, args.distance,
        width, height, display_city, display_country, custom_fonts
    )

    # Pre-project all venue coordinates
    venue_projected = {}
    for month_data in cumulative.values():
        for vid, (count, lat, lon, name) in month_data.items():
            if vid not in venue_projected:
                proj = ox.projection.project_geometry(
                    Point(lon, lat), crs="EPSG:4326", to_crs=crs
                )[0]
                px, py = proj.x, proj.y
                in_bounds = (crop_xlim[0] <= px <= crop_xlim[1] and
                             crop_ylim[0] <= py <= crop_ylim[1])
                venue_projected[vid] = (px, py, in_bounds)

    # Add text/gradients to base and capture as base image
    add_text_and_gradients(ax, theme, point, display_city, display_country,
                           width, height, custom_fonts)
    target_size = (REEL_WIDTH, REEL_HEIGHT)
    base_image = fig_to_image(fig, target_size=target_size)
    base_xlim = ax.get_xlim()
    base_ylim = ax.get_ylim()
    plt.close(fig)

    # Find max checkin count for consistent sizing
    max_count = max(
        count for month_data in cumulative.values()
        for vid, (count, *_) in month_data.items()
        if venue_projected.get(vid, (0, 0, False))[2]
    )

    venue_color = theme.get("venue", theme["text"])
    min_size = 2
    max_size = 14

    # Generate frames
    frames = []
    print(f"Generating {len(months)} frames...")
    for i, month in enumerate(months):
        fig2, ax2 = plt.subplots(figsize=(width, height))
        ax2.set_position((0.0, 0.0, 1.0, 1.0))
        ax2.set_xlim(base_xlim)
        ax2.set_ylim(base_ylim)
        ax2.set_aspect("equal", adjustable="box")
        ax2.axis("off")
        fig2.patch.set_alpha(0)
        ax2.patch.set_alpha(0)

        month_data = cumulative[month]
        venues_in_bounds = 0
        for vid, (count, lat, lon, name) in month_data.items():
            proj = venue_projected.get(vid)
            if proj is None or not proj[2]:
                continue
            venues_in_bounds += 1
            px, py = proj[0], proj[1]
            size = min_size + (max_size - min_size) * (count / max_count)
            ax2.plot(px, py, 'o', color=venue_color, markersize=size,
                     alpha=0.85, zorder=11)

        # HUD: date in top-left corner
        year, mo = month
        label = f"{year}-{mo:02d}"
        total = monthly_totals[month]

        scale_factor = min(height, width) / 12.0
        active_fonts = custom_fonts or FONTS
        if active_fonts:
            font_label = FontProperties(fname=active_fonts["bold"], size=18 * scale_factor)
            font_stats = FontProperties(fname=active_fonts["regular"], size=14 * scale_factor)
        else:
            font_label = FontProperties(family="monospace", weight="bold", size=18 * scale_factor)
            font_stats = FontProperties(family="monospace", size=14 * scale_factor)

        # Month/year where the country label used to be
        ax2.text(0.5, 0.10, label, transform=ax2.transAxes,
                 color=theme["text"], ha="center", fontproperties=font_label, zorder=12)

        # Dynamic stats at bottom where coords used to be
        stats_text = f"{total:,} checkins  ·  {venues_in_bounds:,} places"
        ax2.text(0.5, 0.07, stats_text, transform=ax2.transAxes,
                 color=theme["text"], alpha=0.7, ha="center",
                 fontproperties=font_stats, zorder=12)

        overlay = fig_to_image(fig2, target_size=target_size)
        plt.close(fig2)

        frame = base_image.copy()
        frame = Image.alpha_composite(frame, overlay)
        frames.append(frame.convert("RGB"))

        if (i + 1) % 10 == 0 or i == len(months) - 1:
            print(f"  Frame {i + 1}/{len(months)} ({label} — {total:,} checkins, {venues_in_bounds} places)")

    # Save output
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    output_ext = os.path.splitext(args.output)[1].lower()

    if output_ext == ".mp4":
        print(f"Encoding MP4 at {args.fps}fps with {args.hold_last}s hold on final frame...")
        if frames_to_mp4(frames, args.output, fps=args.fps, hold_last=args.hold_last):
            print(f"✓ Animation saved to {args.output} ({len(frames)} frames + {args.hold_last}s hold)")
        else:
            print("✗ MP4 encoding failed. Install ffmpeg or use .gif output.")
            sys.exit(1)
    else:
        # GIF fallback
        frames[0].save(
            args.output,
            save_all=True,
            append_images=frames[1:],
            duration=args.frame_duration,
            loop=0,
        )
        print(f"✓ Animation saved to {args.output} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
