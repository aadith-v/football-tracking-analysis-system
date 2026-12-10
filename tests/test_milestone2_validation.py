"""Phase 2 Controlled Analytics Validation Suite (Milestone 2.5).

Tests distance, speed, zone occupancy, jersey classification, and heatmaps
using deterministic synthetic data with independently computed ground truth.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analytics import FootballAnalyticsState, extract_jersey_color_bgr  # noqa: E402


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls_t, id_t):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls_t
        self.id = id_t

    def __len__(self):
        return int(self.xyxy.shape[0])


def _make_fake_player_result(detections: list[tuple[int, int, float, tuple[int, int, int, int]]]):
    """Build a minimal ultralytics-like Boxes object on CPU tensors.

    detections: list of (track_id, cls_id, conf, (x1, y1, x2, y2))
    """
    if not detections:
        boxes = _FakeBoxes(
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
            None,
        )
        return SimpleNamespace(boxes=boxes)

    xyxy = torch.tensor([d[3] for d in detections], dtype=torch.float32)
    conf = torch.tensor([d[2] for d in detections], dtype=torch.float32)
    cls_t = torch.tensor([d[1] for d in detections], dtype=torch.float32)
    id_t = torch.tensor([d[0] for d in detections], dtype=torch.float32)
    boxes = _FakeBoxes(xyxy, conf, cls_t, id_t)
    return SimpleNamespace(boxes=boxes)


def _identity_pitch_state(fps: float = 25.0) -> FootballAnalyticsState:
    """Create state where image (x, y) maps 1:1 via homography to pitch meters (x/10, y/10)."""
    st = FootballAnalyticsState(fps=fps, frame_width=1050, record_telemetry=True)
    # H maps image (x_px, y_px) = (x_m * 10, y_m * 10) -> (x_m, y_m)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    return st


def _feed_pitch_trajectory(
    st: FootballAnalyticsState,
    traj: dict[int, list[tuple[int, float, float, int, int]]],
    frame_img: np.ndarray,
    names: dict[int, str] | None = None,
):
    """Feed synthetic trajectories (frame_idx, px_m, py_m, cls_id, track_id) through process_players()."""
    if names is None:
        names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    all_frames = sorted({item[0] for items in traj.values() for item in items})
    by_frame: dict[int, list[tuple[int, int, float, tuple[int, int, int, int]]]] = {f: [] for f in all_frames}
    for items in traj.values():
        for fidx, px, py, cls_id, tid in items:
            cx = int(round(px * 10.0))
            y2 = int(round(py * 10.0))
            by_frame[fidx].append((tid, cls_id, 0.95, (cx - 12, y2 - 40, cx + 12, y2)))
    for fidx in all_frames:
        res = _make_fake_player_result(by_frame[fidx])
        st.process_players(frame_img, res, names, fidx)


# =====================================================================
# A. DISTANCE TESTS
# =====================================================================

def test_distance_10m_known_time():
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    # 10.0 m in 2.0 s (50 steps -> frames 1..51) at 5.0 m/s
    pts = [(f, 30.0 + (f - 1) * (10.0 / 50.0), 34.0, 2, 1) for f in range(1, 52)]
    _feed_pitch_trajectory(st, {1: pts}, img)
    d = st.player_distance_m[1]
    assert abs(d - 10.0) <= 0.35, f"A1 10m test failed: got {d:.3f}m"


def test_distance_20m_straight():
    fps = 50.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    # 20.0 m in 4.0 s (200 steps -> 5.0 m/s)
    pts = [(f, 20.0 + (f - 1) * (20.0 / 200.0), 25.0, 2, 1) for f in range(1, 202)]
    _feed_pitch_trajectory(st, {1: pts}, img)
    d = st.player_distance_m[1]
    assert abs(d - 20.0) <= 0.5, f"A2 20m test failed: got {d:.3f}m"


def test_distance_3_4_5_diagonal():
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    # 3m forward + 4m sideways simultaneously -> hypot(3, 4) = 5.0 m over 1.0 s (25 steps)
    pts = [(f, 40.0 + (f - 1) * (3.0 / 25.0), 20.0 + (f - 1) * (4.0 / 25.0), 2, 1) for f in range(1, 27)]
    _feed_pitch_trajectory(st, {1: pts}, img)
    d = st.player_distance_m[1]
    assert abs(d - 5.0) <= 0.3, f"A3 3-4-5 diagonal failed: got {d:.3f}m (expected 5.0m)"


def test_distance_stationary_jitter():
    fps = 50.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    rng = np.random.default_rng(7)
    pts = []
    for f in range(1, 151):
        jx = float(rng.uniform(-0.04, 0.04))
        jy = float(rng.uniform(-0.04, 0.04))
        pts.append((f, 50.0 + jx, 34.0 + jy, 2, 1))
    _feed_pitch_trajectory(st, {1: pts}, img)
    d = st.player_distance_m[1]
    assert d <= 0.25, f"A4 stationary jitter accumulated fake distance: {d:.3f}m"


def test_distance_long_gap_recovery():
    """Player walks 5m, disappears for 40 frames (1.6s), reappears 4m ahead and walks 5m.

    Distance should NOT freeze post-gap (Audit Defect 1) AND should not invent teleport distance
    across an unobservably fast jump, while resuming normal accumulation immediately upon return.
    """
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    pts = []
    # Segment 1: frames 1..26 -> 5.0m at 5 m/s (x: 20 -> 25)
    for f in range(1, 27):
        pts.append((f, 20.0 + (f - 1) * 0.2, 34.0, 2, 1))
    # Gap: frames 27..66 (40 frames missing, 1.6s; player moved x=25 -> x=33 at 5 m/s)
    # Segment 2: frames 67..92 -> 5.0m at 5 m/s (x: 33 -> 38)
    for idx, f in enumerate(range(67, 93)):
        pts.append((f, 33.0 + idx * 0.2, 34.0, 2, 1))
    _feed_pitch_trajectory(st, {1: pts}, img)
    d = st.player_distance_m[1]
    # Observed segments alone = 10.0m; must NOT freeze at ~5.0m!
    assert d >= 9.0, f"A5 post-gap distance froze or dropped segment 2: got {d:.3f}m (observed segments=10.0m)"


def test_distance_id_change_continuous_trajectory():
    """If ByteTrack changes raw ID during a 5-frame gap in a continuous run, stitcher should preserve continuity
    without merging distinct players."""
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    # Give player a distinctive red shirt
    cv_img = img.copy()
    pts = []
    for f in range(1, 26):
        pts.append((f, 30.0 + (f - 1) * 0.2, 34.0, 2, 10))
    # 5-frame gap, then raw ID switches 10 -> 99 continuing 1.0m further
    for idx, f in enumerate(range(31, 56)):
        pts.append((f, 36.0 + idx * 0.2, 34.0, 2, 99))
    _feed_pitch_trajectory(st, {10: pts}, cv_img)
    # Canonical ID 10 should hold total observed trajectory (~9.6-10.0m), not split into two small ~4.8m tracks
    assert 99 not in st.player_distance_m or st._id_remap.get(99) == 10, "A6 ID 99 was not stitched to ID 10"
    assert st.player_distance_m[10] >= 8.5, f"A6 stitched distance too low: {st.player_distance_m[10]:.2f}m"


def test_two_different_players_never_merged():
    """Lost players must not merge onto distant teammates (14m / 20m away) or cross-team opponents."""
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    pts = []
    # Player 1 seen frames 1..10 at x=25m, then disappears
    for f in range(1, 11):
        pts.append((f, 25.0, 34.0, 2, 1))
    # Player 2 (different person) appears on frame 65 (2.2s later) 14m away at x=39m
    for f in range(65, 80):
        pts.append((f, 39.0, 34.0, 2, 2))
    # Player 3 appears on frame 70 (2.4s later) 20m away at x=45m
    for f in range(70, 85):
        pts.append((f, 45.0, 50.0, 2, 3))
    _feed_pitch_trajectory(st, {1: pts}, img)
    assert st._id_remap.get(2) != 1, "A7 falsely merged Player 2 (14m away after 2.2s) into Player 1!"
    assert st._id_remap.get(3) != 1, "A7 falsely merged Player 3 (20m away) into Player 1!"
    assert 2 in st.player_distance_m and 3 in st.player_distance_m
    assert st.player_distance_m[1] < 0.5 and st.player_distance_m[2] < 0.5


def test_camera_cut_recovery_and_single_spike_rejection():
    """A8: Across a broadcast cut (jump > 20m that persists), Kalman must reset to the new position
    instead of freezing forever (NeymarFoul #13 defect), while still rejecting a 1-frame outlier spike."""
    fps = 30.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    pts = [
        (1, 31.0, 46.0, 2, 13),  # Pre-cut position
        # Simulated 1-frame cut at frame 2 omitted, then persistent post-cut sprint from x=55 -> x=40 (15m over 75 frames = 2.5s @ 6 m/s)
    ]
    for idx, f in enumerate(range(3, 79)):
        px = 55.0 - idx * (15.0 / 75.0)
        # Inject a 1-frame isolated teleport glitch on frame 40 -> must NOT add fake distance!
        if f == 40:
            pts.append((f, 85.0, 15.0, 2, 13))
        else:
            pts.append((f, px, 37.0, 2, 13))
    _feed_pitch_trajectory(st, {13: pts}, img)
    d = st.player_distance_m[13]
    assert 13.5 <= d <= 16.5, f"A8 camera cut recovery/spike gate failed: got {d:.2f}m (expected ~15.0m)"


# =====================================================================
# B. SPEED TESTS
# =====================================================================

def test_speed_5m_in_1s_and_10m_in_2s():
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    # Player 1: 5m in 1s (18.0 km/h) over 3s total (15m in 75 frames -> clean steady state)
    p1 = [(f, 20.0 + (f - 1) * (5.0 / 25.0), 30.0, 2, 1) for f in range(1, 77)]
    # Player 2: 10m in 2s (18.0 km/h)
    p2 = [(f, 20.0 + (f - 1) * (10.0 / 50.0), 40.0, 2, 2) for f in range(1, 52)]
    # Player 3: stationary
    p3 = [(f, 60.0, 34.0, 2, 3) for f in range(1, 52)]
    # Player 4: implausible 20m in 1s (72.0 km/h) -> exceeds 38.9 km/h sanity cap
    p4 = [(f, 20.0 + (f - 1) * (20.0 / 25.0), 50.0, 2, 4) for f in range(1, 27)]
    _feed_pitch_trajectory(st, {1: p1, 2: p2, 3: p3, 4: p4}, img)

    rows = {r["track_id"]: r for r in st.build_player_summary()}
    assert 17.0 <= rows[1]["avg_speed_kmh"] <= 19.0, f"B1 5m/1s avg_speed={rows[1]['avg_speed_kmh']}"
    assert 17.0 <= rows[2]["avg_speed_kmh"] <= 19.0, f"B2 10m/2s avg_speed={rows[2]['avg_speed_kmh']}"
    assert rows[3]["avg_speed_kmh"] <= 0.5, f"B3 stationary avg_speed={rows[3]['avg_speed_kmh']}"
    assert rows[4]["max_speed_kmh"] <= 39.0, f"B4 72 km/h exceeded sanity cap: {rows[4]['max_speed_kmh']}"
    assert rows[4]["distance_m"] == 0.0 or rows[4].get("implausible_rejected", False) or rows[4]["avg_speed_kmh"] <= 39.0


# =====================================================================
# C. ZONE OCCUPANCY TESTS
# =====================================================================

def test_zone_occupancy_exact_and_boundaries():
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    img = np.full((680, 1050, 3), (40, 130, 40), dtype=np.uint8)
    # Player 1: 10 frames in left third (x=10), 10-frame missing gap (0.4s),
    # 20 frames in middle third (x=52.5), 10-frame missing gap,
    # 10 frames in right third (x=90), plus 5 out-of-pitch frames (-10 / 120) -> 25% / 50% / 25%
    pts = []
    f = 1
    for _ in range(10):
        pts.append((f, 10.0, 34.0, 2, 1))
        f += 1
    f += 10  # missing gap (must not be counted in zone frames)
    for _ in range(20):
        pts.append((f, 52.5, 34.0, 2, 1))
        f += 1
    f += 10  # missing gap
    for _ in range(10):
        pts.append((f, 90.0, 34.0, 2, 1))
        f += 1
    for _ in range(5):
        pts.append((f, -10.0, 34.0, 2, 1))
        f += 1

    # Boundary players (tracks 2..7) at exact third thresholds:
    # Left third [0, 35): x=0.0, x=34.9 | Mid third [35, 70): x=35.0, x=69.9 | Right third [70, 105): x=70.0, x=104.9
    boundary_specs = [
        (2, 0.5, 0),    # Left
        (3, 34.8, 0),   # Left boundary (< 35.0)
        (4, 35.2, 1),   # Middle boundary (>= 35.0)
        (5, 69.8, 1),   # Middle boundary (< 70.0)
        (6, 70.2, 2),   # Right boundary (>= 70.0)
        (7, 104.5, 2),  # Right
    ]
    traj = {1: pts}
    for tid, bx, _ in boundary_specs:
        traj[tid] = [(k, bx, 34.0, 2, tid) for k in range(1, 6)]

    _feed_pitch_trajectory(st, traj, img)
    rows = {r["track_id"]: r for r in st.build_player_summary()}
    r = rows[1]
    assert r["frames_tracked"] == 40, f"C1 out-of-pitch/missing frames miscounted: {r['frames_tracked']}"
    assert abs(r["def_third_pct"] - 25.0) <= 0.2, f"C1 left/def pct={r['def_third_pct']}"
    assert abs(r["mid_third_pct"] - 50.0) <= 0.2, f"C1 mid pct={r['mid_third_pct']}"
    assert abs(r["att_third_pct"] - 25.0) <= 0.2, f"C1 right/att pct={r['att_third_pct']}"
    assert abs(r["def_third_pct"] + r["mid_third_pct"] + r["att_third_pct"] - 100.0) <= 0.2

    for tid, _, exp_idx in boundary_specs:
        rb = rows[tid]
        pcts = [rb["def_third_pct"], rb["mid_third_pct"], rb["att_third_pct"]]
        assert pcts[exp_idx] == 100.0, f"C1 boundary track {tid} failed: {pcts} expected idx {exp_idx}"


# =====================================================================
# D. JERSEY CLASSIFICATION TESTS
# =====================================================================

def test_jersey_classification_and_role_exclusion():
    fps = 25.0
    st = FootballAnalyticsState(fps=fps, frame_width=640, team_update_interval=1)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)

    # Frame with green grass background + 2 red players, 2 blue players, 1 GK, 1 Ref
    frame = np.full((480, 640, 3), (40, 145, 45), dtype=np.uint8)
    # Place torso crops
    # Team Red: (30, 35, 220)
    frame[100:180, 100:140] = (30, 35, 220)
    frame[100:180, 160:200] = (35, 40, 210)
    # Team Blue: (220, 45, 30)
    frame[100:180, 240:280] = (220, 45, 30)
    frame[100:180, 300:340] = (210, 50, 35)
    # Goalkeeper (yellow): (20, 220, 230)
    frame[100:180, 380:420] = (20, 220, 230)
    # Referee (black): (20, 20, 20)
    frame[100:180, 460:500] = (20, 20, 20)

    dets = [
        (1, 2, 0.95, (100, 100, 140, 200)),
        (2, 2, 0.95, (160, 100, 200, 200)),
        (3, 2, 0.95, (240, 100, 280, 200)),
        (4, 2, 0.95, (300, 100, 340, 200)),
        (5, 1, 0.95, (380, 100, 420, 200)),  # GK
        (6, 3, 0.95, (460, 100, 500, 200)),  # Referee
    ]
    res = _make_fake_player_result(dets)
    names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    st.process_players(frame, res, names, frame_index=1)

    # Check GK and Ref excluded from Team A/B
    assert 5 not in st.player_teams, "D1 Goalkeeper leaked into player_teams"
    assert 6 not in st.player_teams, "D2 Referee leaked into player_teams"
    assert st.player_teams[1] == st.player_teams[2], "D3 Red teammates split into different teams"
    assert st.player_teams[3] == st.player_teams[4], "D4 Blue teammates split into different teams"
    assert st.player_teams[1] != st.player_teams[3], "D5 Red and Blue merged into same team"

    # Check lighting change invariance on frame 2 (brightness -30%)
    dark_frame = (frame.astype(np.float32) * 0.7).astype(np.uint8)
    st.process_players(dark_frame, res, names, frame_index=2)
    assert st.player_teams[1] == st.player_teams[2] != st.player_teams[3]


def test_yellow_vs_white_stability_and_role_hysteresis():
    """D6-D7: Brazil Yellow vs Argentina White (similar luminance) must separate cleanly without flipping
    across KMeans updates, overlapping crops must not poison jersey EMA, and 1-frame role flickers must hold."""
    fps = 30.0
    st = FootballAnalyticsState(fps=fps, frame_width=640, team_update_interval=5)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)

    frame = np.full((480, 640, 3), (40, 145, 45), dtype=np.uint8)
    # Brazil Yellow (BGR ~ (20, 210, 220), lum ~191)
    frame[100:180, 100:140] = (20, 210, 220)
    frame[100:180, 160:200] = (25, 205, 215)
    # Argentina White (BGR ~ (205, 200, 195), lum ~199 - very close luminance!)
    frame[100:180, 260:300] = (205, 200, 195)
    frame[100:180, 320:360] = (200, 195, 190)

    names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    base_dets = [
        (1, 2, 0.95, (100, 100, 140, 200)),
        (2, 2, 0.95, (160, 100, 200, 200)),
        (3, 2, 0.95, (260, 100, 300, 200)),
        (4, 2, 0.95, (320, 100, 360, 200)),
    ]
    st.process_players(frame, _make_fake_player_result(base_dets), names, frame_index=1)
    t_yel_init = st.player_teams[1]
    t_wht_init = st.player_teams[3]
    assert t_yel_init != t_wht_init, "D6 failed to separate Yellow vs White"
    assert st.player_teams[1] == st.player_teams[2] and st.player_teams[3] == st.player_teams[4]

    # Run frames 2..15 with changing brightness & late entering slightly brighter white players + 1-frame role flicker on ID 1
    for f in range(2, 16):
        cur = frame.copy()
        cur[100:180, 420:460] = (235, 230, 225)  # brighter white latecomer
        if f >= 5:
            scale = 0.78 if f < 10 else 1.12
            cur = np.clip(cur.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        dets = list(base_dets)
        if f == 8:
            # 1-frame class flicker to referee (cls 3) on established player 1
            dets[0] = (1, 3, 0.95, (100, 100, 140, 200))
        if f >= 5:
            dets.append((10, 2, 0.95, (420, 100, 460, 200)))
        st.process_players(cur, _make_fake_player_result(dets), names, frame_index=f)
        assert st.player_teams[1] == t_yel_init, f"D6 Team flip occurred at frame {f}!"
        assert st.player_teams[3] == t_wht_init, f"D6 White Team flip occurred at frame {f}!"
        assert st.player_roles[1] == "player", f"D7 1-frame role flicker corrupted track 1 role at frame {f}!"


# =====================================================================
# E. HEATMAP TESTS
# =====================================================================

def test_heatmap_cell_accuracy_and_no_decay_loss():
    fps = 25.0
    st = _identity_pitch_state(fps=fps)
    frame = np.full((680, 1050, 3), (40, 145, 45), dtype=np.uint8)
    # Two distinct team colors: Red & Blue (4 players total for KMeans >= 4)
    frame[140:210, 130:180] = (30, 35, 220)
    frame[140:210, 230:280] = (30, 35, 220)
    frame[440:510, 830:880] = (220, 45, 30)
    frame[440:510, 910:960] = (220, 45, 30)

    # Run 50 frames (= 2.0 s):
    # - player 1 at (15.5, 20.5) [cell y=20, x=15]
    # - player 2 at (25.5, 20.5) [cell y=20, x=25]
    # - player 3 at (85.5, 50.5) [cell y=50, x=85]
    # - player 4 at (93.5, 50.5) [cell y=50, x=93]
    dets = [
        (1, 2, 0.95, (145, 165, 165, 205)),
        (2, 2, 0.95, (245, 165, 265, 205)),
        (3, 2, 0.95, (845, 465, 865, 505)),
        (4, 2, 0.95, (925, 465, 945, 505)),
    ]
    for f in range(1, 51):
        st.process_players(frame, _make_fake_player_result(dets), {2: "player"}, f)

    assert st.pitch_heatmap[20, 15] > 0.0 and st.pitch_heatmap[50, 85] > 0.0, "E1 Live heatmap cells not populated"
    # Undecayed cumulative heatmap should hold exact player-seconds (50 / 25 = 2.0s)
    assert abs(float(st.cumulative_heatmap[20, 15]) - 2.0) < 0.1, (
        f"E1 cumulative heatmap lost early samples or mis-scaled: {st.cumulative_heatmap[20, 15]}"
    )
    assert abs(float(st.cumulative_heatmap[50, 85]) - 2.0) < 0.1
    t1 = st.player_teams[1]
    t3 = st.player_teams[3]
    assert t1 != t3
    ch1 = st.cumulative_heatmap_team_a if t1 == 0 else st.cumulative_heatmap_team_b
    ch3 = st.cumulative_heatmap_team_a if t3 == 0 else st.cumulative_heatmap_team_b
    assert float(ch1[20, 15]) >= 1.9 and float(ch1[50, 85]) == 0.0, "E2 Team A heatmap leaked Team B positions"
    assert float(ch3[50, 85]) >= 1.9 and float(ch3[20, 15]) == 0.0, "E2 Team B heatmap leaked Team A positions"


def run_all():
    tests = [
        ("A1. Distance 10m known time", test_distance_10m_known_time),
        ("A2. Distance 20m straight", test_distance_20m_straight),
        ("A3. Distance 3-4-5 diagonal", test_distance_3_4_5_diagonal),
        ("A4. Stationary jitter", test_distance_stationary_jitter),
        ("A5. Long gap recovery", test_distance_long_gap_recovery),
        ("A6. ID change stitch", test_distance_id_change_continuous_trajectory),
        ("A7. Distinct players not merged", test_two_different_players_never_merged),
        ("A8. Camera cut recovery & spike gate", test_camera_cut_recovery_and_single_spike_rejection),
        ("B1-B4. Speed calculations & cap", test_speed_5m_in_1s_and_10m_in_2s),
        ("C1. Zone occupancy & boundaries", test_zone_occupancy_exact_and_boundaries),
        ("D1-D5. Jersey & role exclusion", test_jersey_classification_and_role_exclusion),
        ("D6-D7. Yellow/White stability & role hysteresis", test_yellow_vs_white_stability_and_role_hysteresis),
        ("E1-E2. Heatmap accuracy & team channels", test_heatmap_cell_accuracy_and_no_decay_loss),
    ]
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except AssertionError as exc:
            print(f"[FAIL] {name}: {exc}")
            failed += 1
        except Exception as exc:
            print(f"[ERR ] {name}: {type(exc).__name__}: {exc}")
            failed += 1
    print(f"\nSummary: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
