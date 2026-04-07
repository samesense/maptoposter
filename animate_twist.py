#!/usr/bin/env python3
"""
Twist animation: zoomed-in + rotated 90° on first cluster, smoothly
zooming out and untwisting to full city view, then reversing time.

Phases:
  1. Forward: 90° → 0° rotation, zoomed-in → full view, dots accumulate
  2. Hold: pause on the full city view
  3. Reverse: dots disappear newest-first, camera stays at full view
"""

import argparse
import colorsys
import sqlite3
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from io import BytesIO

import matplotlib
matplotlib.use("agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
from matplotlib.font_manager import FontProperties
from PIL import Image
from shapely.geometry import Point

import create_map_poster
from create_map_poster import (
    FONTS,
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

REEL_WIDTH = 1080
REEL_HEIGHT = 1920


def load_checkin_data(db_path):
    con = sqlite3.connect(db_path)
    rows = con.execute(
        """
        SELECT checkins.created, checkins.venue, venues.latitude, venues.longitude, venues.name
        FROM checkins
        JOIN venues ON checkins.venue = venues.id
        WHERE checkins.created IS NOT NULL
          AND venues.latitude IS NOT NULL
          AND venues.longitude IS NOT NULL
        ORDER BY checkins.created
        """
    ).fetchall()
    con.close()

    checkins = []
    for created, vid, lat, lon, name in rows:
        try:
            dt = datetime.fromisoformat(created)
        except ValueError:
            continue
        checkins.append((dt, vid, lat, lon, name or ""))

    print(f"✓ Loaded {len(checkins)} checkins from {db_path}")
    return checkins


def build_monthly_cumulative(checkins):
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

    first_seen = {}
    for month_idx, month in enumerate(months):
        for vid in monthly[month]:
            if vid not in first_seen:
                first_seen[vid] = month_idx

    return months, cumulative, monthly_totals, first_seen


def find_first_cluster_center(checkins, n=10):
    """Find the centroid of the first n checkins."""
    first = checkins[:n]
    avg_lat = sum(c[2] for c in first) / len(first)
    avg_lon = sum(c[3] for c in first) / len(first)
    return avg_lat, avg_lon


def render_map_layer(theme, point, dist, width, height):
    """Render just the map (roads, water, parks) without text. Returns image + metadata."""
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
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # Render to image — use exact figure bounds (no tight crop) to avoid edge artifacts
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=theme["bg"],
                bbox_inches="tight", pad_inches=0)
    buf.seek(0)
    # Load as RGB (not RGBA) to guarantee no transparent edge pixels
    map_image = Image.open(buf).convert("RGB")
    map_image = map_image.resize((REEL_WIDTH, REEL_HEIGHT), Image.LANCZOS)
    map_image = map_image.convert("RGBA")
    plt.close(fig)

    return map_image, crop_xlim, crop_ylim, xlim, ylim, crs


def render_dots_overlay(month_data, venue_projected, venue_color, cool_color, min_size, max_size,
                        max_count, xlim, ylim, width, height,
                        first_seen=None, current_month_idx=0, brightness=0.0):
    """Render venue dots with frontier tint and new-venue pulse.

    brightness: 0.0 = normal frontier tinting, 1.0 = all dots at full venue_color/alpha.
    """
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    vc_rgb = np.array(mcolors.to_rgb(venue_color))
    cc_rgb = np.array(mcolors.to_rgb(cool_color))

    venues_in_bounds = 0
    for vid, (count, lat, lon, name) in month_data.items():
        proj = venue_projected.get(vid)
        if proj is None or not proj[2]:
            continue
        venues_in_bounds += 1
        px, py = proj[0], proj[1]
        size = min_size + (max_size - min_size) * (count / max_count)

        # Frontier tint: blend recency (when first seen) with frequency (visit count)
        # so frequently revisited old spots stay warm, not dim
        if first_seen is not None and current_month_idx > 0:
            age = (current_month_idx - first_seen.get(vid, 0)) / current_month_idx
            recency = 1.0 - age
            frequency = count / max_count
            warmth = max(recency, frequency)
            base_color = tuple(cc_rgb + (vc_rgb - cc_rgb) * warmth)
            base_alpha = 0.5 + 0.45 * warmth
        else:
            base_color = tuple(vc_rgb)
            base_alpha = 0.85

        # Blend toward full brightness
        if brightness > 0.0:
            dot_color = tuple(np.array(base_color) + (vc_rgb - np.array(base_color)) * brightness)
            dot_alpha = base_alpha + (1.0 - base_alpha) * brightness
        else:
            dot_color = base_color
            dot_alpha = base_alpha

        # New-venue pulse: glow ring for venues first seen this month
        is_new = first_seen is not None and first_seen.get(vid) == current_month_idx
        if is_new and brightness < 0.5:
            ax.plot(px, py, 'o', color=venue_color, markersize=size * 2.5,
                    alpha=0.25, zorder=10.5)
            ax.plot(px, py, 'o', color=venue_color, markersize=size * 1.5,
                    alpha=dot_alpha, zorder=11)
        else:
            ax.plot(px, py, 'o', color=dot_color, markersize=size,
                    alpha=dot_alpha, zorder=11)

    # Cluster burst: radial glow when 3+ new venues appear near each other
    new_positions = []
    for vid, (count, lat, lon, name) in month_data.items():
        proj = venue_projected.get(vid)
        if proj is None or not proj[2]:
            continue
        if first_seen is not None and first_seen.get(vid) == current_month_idx:
            new_positions.append((proj[0], proj[1]))

    if len(new_positions) >= 3:
        map_width = xlim[1] - xlim[0]
        cluster_thresh = map_width * 0.05
        # Simple clustering: group new venues within threshold distance
        used = set()
        for i_pos, (x1, y1) in enumerate(new_positions):
            if i_pos in used:
                continue
            cluster = [(x1, y1)]
            used.add(i_pos)
            for j_pos, (x2, y2) in enumerate(new_positions):
                if j_pos in used:
                    continue
                if math.sqrt((x2 - x1)**2 + (y2 - y1)**2) < cluster_thresh:
                    cluster.append((x2, y2))
                    used.add(j_pos)
            if len(cluster) >= 3:
                cx = sum(p[0] for p in cluster) / len(cluster)
                cy = sum(p[1] for p in cluster) / len(cluster)
                for burst_size, burst_alpha in [(70, 0.04), (50, 0.08), (30, 0.15)]:
                    ax.plot(cx, cy, 'o', color=venue_color, markersize=burst_size,
                            alpha=burst_alpha, zorder=10)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=(0, 0, 0, 0),
                bbox_inches="tight", pad_inches=0, transparent=True)
    buf.seek(0)
    overlay = Image.open(buf).convert("RGBA")
    overlay = overlay.resize((REEL_WIDTH, REEL_HEIGHT), Image.LANCZOS)
    plt.close(fig)

    return overlay, venues_in_bounds


def render_trails_overlay(checkins_up_to, venue_projected, venue_color, xlim, ylim, width, height):
    """Render lines connecting venues in chronological visit order."""
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    # Build ordered list of unique venue positions (first visit order)
    seen = set()
    trail_points = []
    for _, vid, _, _, _ in checkins_up_to:
        if vid in seen:
            continue
        seen.add(vid)
        proj = venue_projected.get(vid)
        if proj is None or not proj[2]:
            continue
        trail_points.append((proj[0], proj[1]))

    if len(trail_points) >= 2:
        xs = [p[0] for p in trail_points]
        ys = [p[1] for p in trail_points]
        ax.plot(xs, ys, '-', color=venue_color, linewidth=0.5, alpha=0.15, zorder=5)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=(0, 0, 0, 0),
                bbox_inches="tight", pad_inches=0, transparent=True)
    buf.seek(0)
    overlay = Image.open(buf).convert("RGBA")
    overlay = overlay.resize((REEL_WIDTH, REEL_HEIGHT), Image.LANCZOS)
    plt.close(fig)
    return overlay


def render_text_overlay(theme, display_city, label, stats_text, width, height, fonts,
                        city_alpha=1.0):
    """Render text + gradients as a transparent overlay at target resolution.
    city_alpha: 0.0-1.0 controls city name and divider visibility (for fade-in).
    All text uses venue color for consistency with dots.
    """
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.set_position((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Gradients
    create_gradient_fade(ax, theme['gradient_color'], location='bottom', zorder=10)
    create_gradient_fade(ax, theme['gradient_color'], location='top', zorder=10)

    scale_factor = min(height, width) / 12.0
    active_fonts = fonts or FONTS
    text_color = theme.get("venue", theme["text"])

    if is_latin_script(display_city):
        spaced_city = "  ".join(list(display_city.upper()))
    else:
        spaced_city = display_city

    base_main = 60 * scale_factor
    city_char_count = len(display_city)
    if city_char_count > 10:
        base_main = max(base_main * (10 / city_char_count), 10 * scale_factor)

    if active_fonts:
        font_main = FontProperties(fname=active_fonts["bold"], size=base_main)
        font_label = FontProperties(fname=active_fonts["bold"], size=26 * scale_factor)
        font_stats = FontProperties(fname=active_fonts["regular"], size=22 * scale_factor)
    else:
        font_main = FontProperties(family="monospace", weight="bold", size=base_main)
        font_label = FontProperties(family="monospace", weight="bold", size=26 * scale_factor)
        font_stats = FontProperties(family="monospace", size=22 * scale_factor)

    # City name and divider fade in with city_alpha
    if city_alpha > 0.01:
        ax.text(0.5, 0.14, spaced_city, transform=ax.transAxes,
                color=text_color, alpha=city_alpha, ha="center",
                fontproperties=font_main, zorder=11)
        ax.plot([0.4, 0.6], [0.125, 0.125], transform=ax.transAxes,
                color=text_color, linewidth=1 * scale_factor, alpha=city_alpha, zorder=11)
    ax.text(0.5, 0.10, label, transform=ax.transAxes,
            color=text_color, ha="center", fontproperties=font_label, zorder=11)
    ax.text(0.5, 0.07, stats_text, transform=ax.transAxes,
            color=text_color, alpha=0.85, ha="center", fontproperties=font_stats, zorder=11)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=(0, 0, 0, 0),
                bbox_inches="tight", pad_inches=0, transparent=True)
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    img = img.resize((REEL_WIDTH, REEL_HEIGHT), Image.LANCZOS)
    plt.close(fig)
    return img


def geo_to_normalized(lat, lon, crop_xlim, crop_ylim, crs):
    """Convert lat/lon to normalized 0-1 coordinates within the map crop bounds."""
    proj = ox.projection.project_geometry(
        Point(lon, lat), crs="EPSG:4326", to_crs=crs
    )[0]
    nx = (proj.x - crop_xlim[0]) / (crop_xlim[1] - crop_xlim[0])
    ny = 1.0 - (proj.y - crop_ylim[0]) / (crop_ylim[1] - crop_ylim[0])  # flip y
    return nx, ny


def apply_zoom_rotate(image, angle_deg, zoom, center_nx, center_ny, bg_color):
    """
    Rotate and zoom an image.
    center_nx, center_ny: normalized 0-1 coordinates of the zoom/rotate center.
    zoom=1.0 means full view, zoom=3.0 means 3x zoomed in.
    angle_deg: rotation in degrees.
    """
    w, h = image.size
    cx = center_nx * w
    cy = center_ny * h

    if isinstance(bg_color, str):
        bg_rgb = tuple(int(bg_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
    else:
        bg_rgb = bg_color[:3]

    # Flatten to RGB to avoid alpha anti-aliasing artifacts
    flat = Image.new("RGB", image.size, bg_rgb)
    flat.paste(image, mask=image.split()[3] if image.mode == "RGBA" else None)

    # Add bleed margin so rotated edges never appear in the final crop.
    # At 90° rotation the diagonal is ~sqrt(2) times the side, so we need
    # enough margin that the crop window never hits the original edge.
    bleed = int(max(w, h) * 0.5)
    padded_w = w + 2 * bleed
    padded_h = h + 2 * bleed
    padded = Image.new("RGB", (padded_w, padded_h), bg_rgb)
    padded.paste(flat, (bleed, bleed))
    # Adjust center for the bleed offset
    cx += bleed
    cy += bleed

    # Scale up the image by the zoom factor
    scaled_w = int(padded_w * zoom)
    scaled_h = int(padded_h * zoom)
    scaled = padded.resize((scaled_w, scaled_h), Image.LANCZOS)

    # The center point in scaled space
    scaled_cx = cx * zoom
    scaled_cy = cy * zoom

    # Rotate around the scaled center
    rotated = scaled.rotate(angle_deg, resample=Image.BICUBIC, expand=True,
                            center=(scaled_cx, scaled_cy), fillcolor=bg_rgb)

    # Calculate where our center ended up after rotation with expand
    rot_w, rot_h = rotated.size
    dx = (rot_w - scaled_w) / 2
    dy = (rot_h - scaled_h) / 2
    final_cx = scaled_cx + dx
    final_cy = scaled_cy + dy

    # Always center on the target point — the enlarged map (coverage factor)
    # ensures there's enough content around it at any zoom level
    crop_cx = final_cx
    crop_cy = final_cy

    # Crop the target-sized region — bleed guarantees we never hit the edge
    left = int(crop_cx - w / 2)
    top = int(crop_cy - h / 2)
    right = left + w
    bottom = top + h

    cropped = rotated.crop((left, top, right, bottom))
    result = cropped.convert("RGBA")

    return result


def _render_dots_worker(args):
    """Top-level worker for ProcessPoolExecutor (must be picklable)."""
    return render_dots_overlay(*args)


def _render_trails_worker(args):
    """Top-level worker for ProcessPoolExecutor (must be picklable)."""
    return render_trails_overlay(*args)


def ease_in_out(t):
    """Smooth easing function."""
    return t * t * (3 - 2 * t)


def ease_out_back(t, overshoot=1.70158):
    """Overshoot past target then settle back — satisfying physical landing."""
    t = t - 1
    return t * t * ((overshoot + 1) * t + overshoot) + 1


def frames_to_mp4(frames, output_path, fps=10):
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Writing {len(frames)} frames to temp directory...")
        for i, frame in enumerate(frames):
            frame.save(os.path.join(tmpdir, f"frame_{i:05d}.png"))

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(tmpdir, "frame_%05d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ffmpeg error: {result.stderr}")
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Twist animation: zoom+rotate checkins over time")
    parser.add_argument("--city", "-c", required=True, help="City name")
    parser.add_argument("--country", "-C", required=True, help="Country name")
    parser.add_argument("--db", required=True, help="Path to checkins.db SQLite database")
    parser.add_argument("--theme", "-t", default="noir", help="Theme name")
    parser.add_argument("--distance", "-d", type=int, default=12000, help="Map radius in meters")
    parser.add_argument("--latitude", "-lat", type=float, help="Override latitude")
    parser.add_argument("--longitude", "-long", type=float, help="Override longitude")
    parser.add_argument("--output", "-o", default="posters/checkins_twist.mp4", help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    parser.add_argument("--hold", type=int, default=2, help="Seconds to hold full view (default: 2)")
    parser.add_argument("--start-zoom", type=float, default=3.0, help="Initial zoom factor (default: 3.0)")
    parser.add_argument("--end-zoom", type=float, default=1.0, help="Final zoom factor — below 1.0 zooms out further (default: 1.0)")
    parser.add_argument("--forward-duration", type=float, default=8.0, help="Forward phase duration in seconds (default: 8)")
    parser.add_argument("--reverse-duration", type=float, default=3.0, help="Reverse phase duration in seconds (default: 3)")
    parser.add_argument("--fade-out", type=float, default=1.0, help="Fade to black at end in seconds (default: 1)")
    parser.add_argument("--font-family", type=str, help="Google Fonts family name")
    parser.add_argument("--audio", type=str, help="Path to audio file (mp3/wav) to mux into output")
    parser.add_argument("--trails", action="store_true", help="Draw lines connecting venues in visit order")
    parser.add_argument("--seasons", action="store_true", help="Tint map by season (warm summers, cool winters)")
    args = parser.parse_args()

    width = 9.0
    height = 16.0

    theme = load_theme(args.theme)
    create_map_poster.THEME = theme
    bg_color = tuple(int(theme["bg"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) + (255,)

    custom_fonts = None
    if args.font_family:
        custom_fonts = load_fonts(args.font_family)

    if args.latitude and args.longitude:
        point = (args.latitude, args.longitude)
    else:
        point = get_coordinates(args.city, args.country)

    # Load checkin data
    checkins = load_checkin_data(args.db)
    if not checkins:
        print("No checkins matched to venues.")
        sys.exit(1)

    months, cumulative, monthly_totals, first_seen = build_monthly_cumulative(checkins)
    print(f"✓ {len(months)} months of data: {months[0][0]}/{months[0][1]:02d} - {months[-1][0]}/{months[-1][1]:02d}")

    # Render map larger than needed so rotated frames always have map content
    # At 90° rotation on a 9:16 frame, the diagonal exceeds the short side
    coverage = math.sqrt(width**2 + height**2) / min(width, height)
    render_dist = int(args.distance * coverage)
    print(f"Rendering base map at {render_dist}m (coverage factor {coverage:.2f}x)...")
    map_image, crop_xlim, crop_ylim, xlim, ylim, crs = render_map_layer(
        theme, point, render_dist, width, height
    )

    # Pre-project venues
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

    # Find first cluster center using only in-bounds checkins
    in_bounds_vids = {vid for vid, (_, _, ib) in venue_projected.items() if ib}
    in_bounds_checkins = [(dt, vid, lat, lon, name) for dt, vid, lat, lon, name in checkins
                          if vid in in_bounds_vids]
    cluster_lat, cluster_lon = find_first_cluster_center(in_bounds_checkins)
    cluster_nx, cluster_ny = geo_to_normalized(cluster_lat, cluster_lon, crop_xlim, crop_ylim, crs)
    print(f"✓ First cluster center: {cluster_lat:.4f}, {cluster_lon:.4f}")
    print(f"✓ Cluster normalized: ({cluster_nx:.3f}, {cluster_ny:.3f})")

    max_count = max(
        count for month_data in cumulative.values()
        for vid, (count, *_) in month_data.items()
        if venue_projected.get(vid, (0, 0, False))[2]
    )

    venue_color = theme.get("venue", theme["text"])
    vc_rgb = mcolors.to_rgb(venue_color)
    h, s, v = colorsys.rgb_to_hsv(*vc_rgb)
    cool_color = colorsys.hsv_to_rgb(
        h + (0.6 - h) * 0.5,
        s * 0.3,
        v * 0.5,
    )
    min_size = 2
    max_size = 14

    # Zoom range: "full view" means showing args.distance area, not the enlarged render
    # So end zoom = coverage (cropping the enlarged map to the intended area)
    # --end-zoom < 1.0 zooms out further than the default crop
    end_zoom = coverage * args.end_zoom
    effective_start_zoom = args.start_zoom * coverage

    n_forward = int(args.fps * args.forward_duration)
    n_hold = int(args.fps * args.hold)
    n_reverse = int(args.fps * args.reverse_duration)
    n_fadeout = int(args.fps * args.fade_out)
    total_frames = n_forward + n_hold + n_reverse + n_fadeout
    n_months = len(months)
    print(f"Generating {total_frames} frames ({n_forward} forward + {n_hold} hold + {n_reverse} reverse + {n_fadeout} fade-out)...")

    # Pre-render dot overlays in parallel (matplotlib needs separate processes)
    n_workers = min(os.cpu_count() or 4, len(months))
    print(f"  Pre-rendering dot overlays ({n_workers} workers)...")
    dot_args = [
        (cumulative[month], venue_projected, venue_color, cool_color,
         min_size, max_size, max_count, xlim, ylim, width, height,
         first_seen, month_idx)
        for month_idx, month in enumerate(months)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        dot_results = list(pool.map(_render_dots_worker, dot_args))
    dot_overlays = [r[0] for r in dot_results]
    dot_meta = []
    for month_idx, month in enumerate(months):
        year, mo = month
        venues_in_bounds = dot_results[month_idx][1]
        dot_meta.append((f"{year}-{mo:02d}", monthly_totals[month], venues_in_bounds))

    # Pre-render bright dot overlays for reverse phase (all dots at full brightness)
    print(f"  Pre-rendering bright dot overlays ({n_workers} workers)...")
    bright_dot_args = [
        (cumulative[month], venue_projected, venue_color, cool_color,
         min_size, max_size, max_count, xlim, ylim, width, height,
         first_seen, month_idx, 1.0)
        for month_idx, month in enumerate(months)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        bright_dot_results = list(pool.map(_render_dots_worker, bright_dot_args))
    bright_dot_overlays = [r[0] for r in bright_dot_results]

    # Pre-render trail overlays in parallel if --trails enabled
    trail_overlays = None
    if args.trails:
        print(f"  Pre-rendering trail overlays ({n_workers} workers)...")
        trail_args = []
        for month_idx, month in enumerate(months):
            checkins_up_to = [c for c in in_bounds_checkins
                              if (c[0].year, c[0].month) <= month]
            trail_args.append((checkins_up_to, venue_projected, venue_color,
                               xlim, ylim, width, height))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            trail_overlays = list(pool.map(_render_trails_worker, trail_args))

    # Pre-compute season tints if --seasons enabled
    SEASON_COLORS = {
        12: (0.4, 0.5, 0.8), 1: (0.4, 0.5, 0.8), 2: (0.4, 0.5, 0.8),   # winter
        3: (0.5, 0.8, 0.5), 4: (0.5, 0.8, 0.5), 5: (0.5, 0.8, 0.5),     # spring
        6: (0.9, 0.7, 0.3), 7: (0.9, 0.7, 0.3), 8: (0.9, 0.7, 0.3),     # summer
        9: (0.8, 0.5, 0.3), 10: (0.8, 0.5, 0.3), 11: (0.8, 0.5, 0.3),   # autumn
    }
    season_tints = None
    if args.seasons:
        season_tints = []
        for year, mo in months:
            r, g, b = SEASON_COLORS[mo]
            tint = Image.new("RGBA", (REEL_WIDTH, REEL_HEIGHT),
                             (int(r * 255), int(g * 255), int(b * 255), 18))
            season_tints.append(tint)

    frames = []

    # === PHASE 1: Forward (zoom out + untwist + accumulate dots) ===
    def render_forward_frame(i):
        raw_t = i / max(n_forward - 1, 1)
        t = ease_in_out(raw_t)
        t_zoom = ease_out_back(raw_t)
        angle = 90.0 * (1.0 - t)
        zoom = effective_start_zoom + (end_zoom - effective_start_zoom) * t_zoom
        city_alpha = t

        month_t = t * n_months
        month_idx = min(int(month_t), n_months - 1)
        month_idx_next = min(month_idx + 1, n_months - 1)
        frac = month_t - month_idx if month_idx < n_months - 1 else 0.0

        if frac > 0.001 and month_idx != month_idx_next:
            blended_dots = Image.blend(dot_overlays[month_idx], dot_overlays[month_idx_next], frac)
        else:
            blended_dots = dot_overlays[month_idx]

        base = map_image.copy()
        if season_tints is not None:
            base = Image.alpha_composite(base, season_tints[month_idx])
        if trail_overlays is not None:
            if frac > 0.001 and month_idx != month_idx_next:
                blended_trails = Image.blend(trail_overlays[month_idx], trail_overlays[month_idx_next], frac)
            else:
                blended_trails = trail_overlays[month_idx]
            base = Image.alpha_composite(base, blended_trails)
        combined = Image.alpha_composite(base, blended_dots)

        map_frame = apply_zoom_rotate(combined, angle, zoom, cluster_nx, cluster_ny, bg_color)

        label, total, venues_in_bounds = dot_meta[month_idx]
        stats_text = f"{total:,} checkins  ·  {venues_in_bounds:,} places"
        text_overlay = render_text_overlay(theme, args.city, label, stats_text,
                                           width, height, custom_fonts,
                                           city_alpha=city_alpha)

        map_frame = map_frame.convert("RGBA")
        final = Image.alpha_composite(map_frame, text_overlay)
        return final.convert("RGB"), i, label, angle, zoom, city_alpha

    print("  Rendering forward frames...")
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        forward_results = list(pool.map(render_forward_frame, range(n_forward)))
    for result in forward_results:
        frame, i, label, angle, zoom, city_alpha = result
        frames.append(frame)
        if (i + 1) % 30 == 0 or i == n_forward - 1:
            print(f"  Forward {i+1}/{n_forward} ({label}, {angle:.1f}°, {zoom:.1f}x, city:{city_alpha:.2f})")

    # === PHASE 2: Hold (brighten all dots, pulse, then stay bright) ===
    # Split hold into: ramp up (30%), pulse (20%), settle bright (50%)
    n_brighten = max(1, int(n_hold * 0.3))
    n_pulse = max(1, int(n_hold * 0.2))
    n_settle = n_hold - n_brighten - n_pulse

    final_month = months[-1]
    final_month_idx = n_months - 1

    def render_hold_frame(brightness):
        overlay, _ = render_dots_overlay(
            cumulative[final_month], venue_projected, venue_color, cool_color,
            min_size, max_size, max_count, xlim, ylim, width, height,
            first_seen=first_seen, current_month_idx=final_month_idx,
            brightness=brightness)
        base = map_image.copy()
        if season_tints is not None:
            base = Image.alpha_composite(base, season_tints[final_month_idx])
        if trail_overlays is not None:
            base = Image.alpha_composite(base, trail_overlays[final_month_idx])
        combined = Image.alpha_composite(base, overlay)
        map_frame = apply_zoom_rotate(combined, 0, end_zoom, cluster_nx, cluster_ny, bg_color)

        label, total, venues_in_bounds = dot_meta[final_month_idx]
        stats_text = f"{total:,} checkins  ·  {venues_in_bounds:,} places"
        text_overlay = render_text_overlay(theme, args.city, label, stats_text,
                                           width, height, custom_fonts)
        mf = map_frame.convert("RGBA")
        return Image.alpha_composite(mf, text_overlay).convert("RGB")

    print(f"  Rendering hold frames ({n_brighten} brighten + {n_pulse} pulse + {n_settle} settle)...")
    # Ramp brightness 0 → 1
    for i in range(n_brighten):
        b = i / max(n_brighten - 1, 1)
        frames.append(render_hold_frame(b))
    # Pulse: 1.0 → dip to 0.7 → back to 1.0 (sine wave)
    for i in range(n_pulse):
        t = i / max(n_pulse - 1, 1)
        b = 1.0 - 0.3 * math.sin(t * math.pi)
        frames.append(render_hold_frame(b))
    # Settle at full brightness
    bright_frame = render_hold_frame(1.0)
    for _ in range(n_settle):
        frames.append(bright_frame)
    print(f"  Hold {n_hold} frames ({args.hold}s)")

    # === PHASE 3: Reverse (newest dots disappear first, camera stays at 0°/1x) ===
    def render_reverse_frame(i):
        t = ease_in_out(i / max(n_reverse - 1, 1))
        rev_t = t * n_months
        month_idx = max(0, n_months - 1 - int(rev_t))
        month_idx_prev = max(0, month_idx - 1)
        frac = rev_t - int(rev_t) if month_idx > 0 else 0.0

        if frac > 0.001 and month_idx != month_idx_prev:
            blended_dots = Image.blend(bright_dot_overlays[month_idx], bright_dot_overlays[month_idx_prev], frac)
        else:
            blended_dots = bright_dot_overlays[month_idx]

        base = map_image.copy()
        if season_tints is not None:
            base = Image.alpha_composite(base, season_tints[month_idx])
        if trail_overlays is not None:
            if frac > 0.001 and month_idx != month_idx_prev:
                blended_trails = Image.blend(trail_overlays[month_idx], trail_overlays[month_idx_prev], frac)
            else:
                blended_trails = trail_overlays[month_idx]
            base = Image.alpha_composite(base, blended_trails)
        combined = Image.alpha_composite(base, blended_dots)
        map_frame_static = apply_zoom_rotate(combined, 0, end_zoom, cluster_nx, cluster_ny, bg_color)

        label, total, venues_in_bounds = dot_meta[month_idx]
        stats_text = f"{total:,} checkins  ·  {venues_in_bounds:,} places"
        text_overlay = render_text_overlay(theme, args.city, label, stats_text,
                                           width, height, custom_fonts)

        mf = map_frame_static.convert("RGBA")
        final = Image.alpha_composite(mf, text_overlay)
        return final.convert("RGB"), i, label

    print("  Rendering reverse frames...")
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        reverse_results = list(pool.map(render_reverse_frame, range(n_reverse)))
    for result in reverse_results:
        frame, i, label = result
        frames.append(frame)
        if (i + 1) % 30 == 0 or i == n_reverse - 1:
            print(f"  Reverse {i+1}/{n_reverse} ({label})")

    # === PHASE 4: Fade to black ===
    if n_fadeout > 0:
        last_frame = frames[-1].convert("RGBA")
        if isinstance(bg_color, str):
            bg_rgb = tuple(int(bg_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        else:
            bg_rgb = bg_color[:3]
        black_frame = Image.new("RGBA", last_frame.size, (*bg_rgb, 255))
        for i in range(n_fadeout):
            t = i / max(n_fadeout - 1, 1)
            blended = Image.blend(last_frame, black_frame, t)
            frames.append(blended.convert("RGB"))
        print(f"  Fade-out {n_fadeout} frames ({args.fade_out}s)")

    # Encode
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    print(f"Encoding MP4 at {args.fps}fps...")
    if not frames_to_mp4(frames, args.output, fps=args.fps):
        print("✗ MP4 encoding failed.")
        sys.exit(1)

    duration = len(frames) / args.fps
    print(f"✓ Saved to {args.output} ({len(frames)} frames, {duration:.1f}s)")

    if args.audio:
        print(f"Muxing audio from {args.audio}...")
        probe_cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1", args.output]
        probe = subprocess.run(probe_cmd, capture_output=True, text=True)
        vdur = float(probe.stdout.strip())
        fade_start = max(0, vdur - 2)

        tmp_output = args.output + f".tmp{os.getpid()}.mp4"
        mux_cmd = [
            "ffmpeg", "-y", "-i", args.output, "-i", args.audio,
            "-filter_complex", f"[1:a]afade=t=out:st={fade_start}:d=2[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", tmp_output,
        ]
        mux_result = subprocess.run(mux_cmd, capture_output=True, text=True)
        if mux_result.returncode == 0:
            os.replace(tmp_output, args.output)
            print(f"✓ Audio muxed into {args.output}")
        else:
            print(f"⚠ Audio mux failed: {mux_result.stderr[:200]}")
            if os.path.exists(tmp_output):
                os.remove(tmp_output)


if __name__ == "__main__":
    main()
