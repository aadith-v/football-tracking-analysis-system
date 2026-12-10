"""Unit tests for Milestone 2: grass-masked jersey colors, calibrated metric stats, and heatmaps."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from analytics import FootballAnalyticsState, extract_jersey_color_bgr


def test_grass_masked_jersey_color():
    # Red jersey center surrounded by green pitch turf border (BGR)
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    crop[:] = (40, 145, 45)  # green grass BGR
    crop[10:30, 10:30] = (30, 35, 220)  # bright red jersey (50% area -> >22% non-green)
    col = extract_jersey_color_bgr(crop)
    assert col is not None
    assert col[2] > 180 and col[1] < 60, f"Grass bled into red jersey color: {col}"

    # Pure green-kit fallback should still return a valid BGR average
    green_kit = np.full((40, 40, 3), (45, 140, 50), dtype=np.uint8)
    col_g = extract_jersey_color_bgr(green_kit)
    assert col_g is not None and col_g[1] > 100
    print("[PASS] Grass-masked jersey extraction (red+turf & green-kit fallback)")


def test_calibrated_metric_distance_and_speed():
    fps = 50.0
    st = FootballAnalyticsState(fps=fps, frame_width=1920)

    # 1. Stationary player with +/- 0.015m jitter -> noise deadband keeps distance & speed ~0
    for f in range(1, 51):
        jitter = 0.01 if (f % 2 == 0) else -0.01
        st._update_metric_analytics(track_id=1, frame_index=f, spx=50.0 + jitter, spy=34.0, team_id=0)
    assert st.player_distance_m[1] < 0.05, f"Stationary player gained fake distance: {st.player_distance_m[1]}"
    assert st.player_speed_kmh[1] < 0.5, f"Stationary player had fake speed: {st.player_speed_kmh[1]}"

    # 2. Constant 6.0 m/s runner (21.6 km/h) over 2.0 seconds (100 frames) -> 12.0 meters
    for f in range(1, 102):
        px = 20.0 + (f - 1) * (6.0 / fps)
        st._update_metric_analytics(track_id=2, frame_index=f, spx=px, spy=34.0, team_id=1)

    dist = st.player_distance_m[2]
    max_kmh = st.player_max_speed_kmh[2]
    assert 11.5 <= dist <= 12.2, f"Expected ~12.0m, got {dist:.2f}m"
    assert 20.5 <= max_kmh <= 22.5, f"Expected ~21.6 km/h, got {max_kmh:.2f} km/h"

    # 3. Verify team heatmaps & summary
    assert st.pitch_heatmap_team_a.sum() > 0
    assert st.pitch_heatmap_team_b.sum() > 0
    st.player_roles[1] = "player"
    st.player_roles[2] = "player"
    st.player_teams[1] = 0
    st.player_teams[2] = 1
    summary = st.build_player_summary()
    assert summary[0]["track_id"] == 2
    assert summary[0]["team"] == "Team B"
    print(f"[PASS] Calibrated metric distance/speed: 12.0m -> {dist:.2f}m, 21.6 km/h -> {max_kmh:.2f} km/h")


if __name__ == "__main__":
    test_grass_masked_jersey_color()
    test_calibrated_metric_distance_and_speed()
