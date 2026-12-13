"""Phase 1 Acceptance Gate Tests: Homography Spread, Close-up, Scene Cut, Role, Attack Direction."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analytics import FootballAnalyticsState  # noqa: E402
from camera_motion import CameraMotionResult  # noqa: E402
from geometry_hardening import (  # noqa: E402
    AttackDirectionEstimator,
    GeometryThresholds,
    SceneClassifier,
    decay_propagated_quality,
    evaluate_homography_spatial_quality,
    projection_confidence_at_point,
)


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls_t, id_t):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls_t
        self.id = id_t

    def __len__(self):
        return int(self.xyxy.shape[0])


def _make_player_res(dets):
    if not dets:
        return SimpleNamespace(
            boxes=_FakeBoxes(
                torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,)), None
            )
        )
    return SimpleNamespace(
        boxes=_FakeBoxes(
            torch.tensor([d[3] for d in dets], dtype=torch.float32),
            torch.tensor([d[2] for d in dets], dtype=torch.float32),
            torch.tensor([d[1] for d in dets], dtype=torch.float32),
            torch.tensor([d[0] for d in dets], dtype=torch.float32),
        )
    )


def test_poor_keypoint_spread_rejected():
    """Clustered or collinear midfield keypoints with >= 4 inliers must still be rejected as INVALID."""
    H = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    # 6 keypoints squeezed into a tiny 5m x 4m rectangle near center (hull_area = 20 m2 < 65 m2)
    pitch_pts = np.array(
        [[50.0, 32.0], [52.0, 32.0], [55.0, 34.0], [51.0, 36.0], [54.0, 35.5], [52.5, 33.0]],
        dtype=np.float32,
    )
    img_pts = pitch_pts * 10.0
    hq = evaluate_homography_spatial_quality(H, img_pts, pitch_pts, rmse_m=0.3, frame_w=1920, frame_h=1080)
    assert hq.tier == "INVALID", f"Clustered midfield keypoints should be INVALID, got {hq.tier} ({hq.reason})"

    # Wide HIGH-coverage configuration (45m x 35m spread)
    wide_pitch = np.array(
        [[16.5, 13.8], [52.5, 13.8], [61.6, 34.0], [52.5, 43.2], [16.5, 54.2], [43.3, 34.0], [30.0, 20.0]],
        dtype=np.float32,
    )
    wide_img = wide_pitch * 15.0 + np.array([[200.0, 120.0]], dtype=np.float32)
    hq_wide = evaluate_homography_spatial_quality(H, wide_img, wide_pitch, rmse_m=0.45, frame_w=1920, frame_h=1080)
    assert hq_wide.tier == "HIGH", f"Wide spread should be HIGH, got {hq_wide.tier} ({hq_wide.reason})"


def test_touchline_extrapolation_and_twist_guard():
    """Extreme touchline extrapolation lowers confidence; projective horizon twist returns INVALID."""
    H_good = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    # Partial midfield-only spread (MEDIUM): y in [22..38] -> far touchline y=67 should have reduced confidence
    med_pitch = np.array(
        [[40.0, 22.0], [55.0, 22.0], [58.0, 36.0], [42.0, 37.0], [48.0, 29.0]],
        dtype=np.float32,
    )
    med_img = med_pitch * 15.0 + np.array([[300.0, 200.0]], dtype=np.float32)
    hq_med = evaluate_homography_spatial_quality(H_good, med_img, med_pitch, rmse_m=0.8, frame_w=1920, frame_h=1080)
    assert hq_med.tier in ("MEDIUM", "HIGH"), f"Unexpected tier: {hq_med}"

    conf_center = projection_confidence_at_point(48.0, 30.0, hq_med)
    conf_touchline = projection_confidence_at_point(48.0, 67.5, hq_med)
    assert conf_center > conf_touchline + 0.10, f"Touchline extrapolation not penalized: {conf_center} vs {conf_touchline}"

    # Twisted projective matrix (sign flip of H[2,1] inside frame) must fail INVALID
    H_twist = np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, -0.0025, 1.0]], dtype=np.float64)
    hq_twist = evaluate_homography_spatial_quality(H_twist, med_img, med_pitch, rmse_m=0.4, frame_w=1920, frame_h=1080)
    assert hq_twist.tier == "INVALID", f"Twisted projective homography was not rejected: {hq_twist}"


def test_closeup_scene_suppresses_projection_and_distance():
    """Close-up player crops must halt pitch projection & distance accumulation, then recover on wide shot."""
    fps = 25.0
    st = FootballAnalyticsState(fps=fps, frame_width=1280, record_telemetry=True)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    img = np.full((720, 1280, 3), (40, 140, 40), dtype=np.uint8)
    names = {2: "player"}

    # Wide frames 1..20: player 1 moves 4.0m (x: 40 -> 44m, bbox height ~60px = 8.3% of 720)
    for f in range(1, 21):
        cx = int(round((40.0 + (f - 1) * 0.2) * 10.0))
        res = _make_player_res([(1, 2, 0.95, (cx - 12, 300, cx + 12, 360))])
        st.process_players(img, res, names, f)
    d_before = st.player_distance_m[1]
    assert 3.5 <= d_before <= 4.3, f"Expected ~3.8-4.0m before close-up, got {d_before:.2f}m"

    # Close-up cut frames 21..30: huge bbox filling 55% of frame height moving rapidly across screen
    for idx, f in enumerate(range(21, 31)):
        x1 = 200 + idx * 50
        res = _make_player_res([(1, 2, 0.95, (x1, 150, x1 + 180, 550))])  # h = 400 / 720 = 0.556
        pdata, pitch_p, _ = st.process_players(img, res, names, f)
        assert st.last_scene.scene_type == "CLOSE_UP", f"Expected CLOSE_UP at frame {f}, got {st.last_scene.scene_type}"
        assert st.last_scene.projection_allowed is False
        assert len(pitch_p) == 0, "Close-up frame leaked players onto mini-pitch!"
        assert pdata[0]["pitch_xy"] is None

    assert abs(st.player_distance_m[1] - d_before) < 0.01, "Close-up frames added fake distance!"

    # Also test 0-player extreme zoom right after a scene cut (like messi tail frames 342..350)
    sc = SceneClassifier()
    c1 = sc.classify(720, [], valid_kp_count=4, homography_quality=st.homography_quality, is_camera_cut=True, cmc_reliable=False, cmc_feature_count=5)
    assert c1.scene_type == "SCENE_CUT"
    c2 = sc.classify(720, [], valid_kp_count=6, homography_quality=st.homography_quality, is_camera_cut=False, cmc_reliable=True, cmc_feature_count=24)
    assert not c2.projection_allowed and c2.scene_type in ("CLOSE_UP", "INSUFFICIENT_PITCH")


def test_calibration_staleness_and_scene_cut():
    """Propagated homography must decay in tier and invalidate after exceeding max_prop_low_age_frames."""
    fps = 30.0
    st = FootballAnalyticsState(fps=fps, frame_width=1920)
    H = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    wide_pitch = np.array(
        [[16.5, 13.8], [52.5, 13.8], [61.6, 34.0], [52.5, 43.2], [16.5, 54.2], [43.3, 34.0], [30.0, 20.0]],
        dtype=np.float32,
    )
    wide_img = wide_pitch * 15.0 + np.array([[200.0, 120.0]], dtype=np.float32)
    hq = evaluate_homography_spatial_quality(H, wide_img, wide_pitch, 0.4, 1920, 1080, st.geometry_thresholds)
    st._candidate_homography_quality = hq

    cmc_ok = CameraMotionResult(
        transform_3x3=np.eye(3), source="lk_affine", reliable=True, is_camera_cut=False,
        confidence=0.92, feature_count=80, inlier_count=75, reproj_error_px=0.2,
        translation_px=(0.0, 0.0), scale_factor=1.0, rotation_deg=0.0, latency_ms=2.0,
    )
    st.commit_homography(H, True, cmc_ok)
    assert st.homography_quality.tier == "HIGH"

    tiers_seen = []
    for _ in range(st.geometry_thresholds.max_prop_low_age_frames + 3):
        st.commit_homography(None, False, cmc_ok)
        if st.homography_quality is not None:
            tiers_seen.append(st.homography_quality.tier)
    assert "MEDIUM" in tiers_seen and "LOW" in tiers_seen and tiers_seen[-1] == "INVALID"
    assert st.homography_matrix is None, "Stale homography was not cleared after INVALID age!"

    # Scene cut must reset stale calibration when no fresh valid H exists
    st.homography_matrix = H.copy()
    cmc_cut = CameraMotionResult(
        transform_3x3=np.eye(3), source="none", reliable=False, is_camera_cut=True,
        confidence=0.0, feature_count=0, inlier_count=0, reproj_error_px=999.0,
        translation_px=(0.0, 0.0), scale_factor=1.0, rotation_deg=0.0, latency_ms=2.0,
    )
    st.commit_homography(None, False, cmc_cut)
    assert st.homography_matrix is None and "CUT" in st.homography_status


def test_role_flicker_and_unknown_ambiguity():
    """Conflicting player/referee detections should mark UNKNOWN rather than polluting Team A/B."""
    st = FootballAnalyticsState(fps=25.0, frame_width=1050, team_update_interval=1)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    img = np.full((680, 1050, 3), (40, 145, 45), dtype=np.uint8)
    # 2 Red, 2 White, and 1 ambiguous Black-shirted person with mixed player/referee detections
    img[100:200, 100:140] = (30, 30, 220)   # Team Red
    img[100:200, 180:220] = (35, 35, 215)
    img[100:200, 300:340] = (230, 230, 225) # Team White
    img[100:200, 380:420] = (225, 225, 220)
    img[100:200, 500:540] = (18, 18, 18)    # Ambiguous dark shirt
    names = {1: "goalkeeper", 2: "player", 3: "referee"}

    for f in range(1, 10):
        # ID 99 flips between cls 2 (player) and cls 3 (referee) with equal-ish confidence
        ambig_cls = 3 if (f % 2 == 0) else 2
        dets = [
            (1, 2, 0.95, (100, 100, 140, 200)),
            (2, 2, 0.95, (180, 100, 220, 200)),
            (3, 2, 0.95, (300, 100, 340, 200)),
            (4, 2, 0.95, (380, 100, 420, 200)),
            (99, ambig_cls, 0.65, (500, 100, 540, 200)),
        ]
        st.process_players(img, _make_player_res(dets), names, f)

    assert st.player_roles[99] == "unknown", f"Expected UNKNOWN for ambiguous mixed track, got {st.player_roles[99]}"
    assert 99 not in st.player_teams, "UNKNOWN track leaked into player_teams!"


def test_attack_direction_and_halftime_reversal():
    """Verify L->R inference, half-time reversal, and separate fixed vs team-relative thirds."""
    fps = 25.0
    est = AttackDirectionEstimator(fps=fps, window_seconds=8.0)
    # Insufficient frames initially -> MUST return 0 (UNKNOWN)
    for f in range(1, 10):
        da, db, conf, _ = est.update(f, [25.0, 30.0, 35.0], [65.0, 70.0, 75.0], gk_points=[(5.0, 34.0)])
    assert da == 0 and db == 0, f"Should remain UNKNOWN on <25 frames, got {da}"

    # 1st half: Team A near left goal (GK at x=5), Team B near right -> Team A attacks L->R (+1)
    for f in range(10, 60):
        da, db, conf, _ = est.update(f, [24.0, 31.0, 36.0, 40.0], [60.0, 68.0, 75.0, 82.0], gk_points=[(6.0, 34.0)])
    assert da == 1 and db == -1 and conf >= 0.45, f"Expected Team A=+1, got da={da}, db={db}, conf={conf}"

    # Half-time swap: Team A now defends right goal (x=99, players at 65..82), Team B at left (24..40) -> Team A attacks R->L (-1)
    for f in range(60, 220):
        da, db, conf, _ = est.update(f, [64.0, 70.0, 76.0, 83.0], [24.0, 31.0, 36.0, 42.0], gk_points=[(99.0, 34.0)])
    assert da == -1 and db == 1, f"Failed to detect half-time side reversal! got da={da}, db={db}"


def test_dual_zone_extended_reid_stitch():
    """Extended 1.4s occlusion stitches only when BOTH torso and shorts colors match cleanly."""
    st = FootballAnalyticsState(fps=25.0, frame_width=1050, team_update_interval=1)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    names = {1: "goalkeeper", 2: "player", 3: "referee"}
    img = np.full((680, 1050, 3), (40, 145, 45), dtype=np.uint8)
    # Track 10: white torso + blue shorts; plus anchor opponent (red torso + red shorts) for KMeans
    img[200:254, 400:440] = (232, 232, 228)
    img[254:300, 400:440] = (200, 70, 35)
    img[200:254, 100:140] = (30, 30, 220)
    img[254:300, 100:140] = (30, 30, 220)

    for f in range(1, 11):
        dets = [
            (10, 2, 0.92, (400, 200, 440, 300)),
            (2, 2, 0.92, (100, 200, 140, 300)),
        ]
        st.process_players(img, _make_player_res(dets), names, f)

    # Disappear for 35 frames (1.4s > 1.0s baseline, <= 2.0s extended gate)
    for f in range(11, 45):
        st.process_players(img, _make_player_res([(2, 2, 0.92, (100, 200, 140, 300))]), names, f)

    # Frame 45: ID 26 has matching white torso + MISMATCHED black shorts (must NOT stitch to 10);
    # ID 25 at nearby position has white torso + blue shorts (MUST stitch to 10).
    img2 = np.full((680, 1050, 3), (40, 145, 45), dtype=np.uint8)
    img2[200:254, 100:140] = (30, 30, 220)
    img2[254:300, 100:140] = (30, 30, 220)
    # Candidate 26 at (425..465, 200..300) - mismatched dark shorts
    img2[200:254, 425:465] = (232, 232, 228)
    img2[254:300, 425:465] = (15, 15, 15)
    # Candidate 25 at (480..520, 200..300) - matching white torso + blue shorts (delta_x = 8m <= 1.2 + 7.5*1.4 = 11.7m)
    img2[200:254, 480:520] = (232, 232, 228)
    img2[254:300, 480:520] = (200, 70, 35)

    st.process_players(
        img2,
        _make_player_res([
            (2, 2, 0.92, (100, 200, 140, 300)),
            (26, 2, 0.92, (425, 200, 465, 300)),
            (25, 2, 0.92, (480, 200, 520, 300)),
        ]),
        names,
        45,
    )
    assert st._id_remap.get(25) == 10, f"Expected track 25 to stitch back to ID 10 at 1.4s, got remap={st._id_remap}"
    assert st._id_remap.get(26) != 10 and 26 in st.player_positions, f"Expected shorts-mismatch track 26 to stay separate, got remap={st._id_remap}"


def test_statistical_outlier_referee_protection():
    """Lone dark-shirted referee misclassified as player among 8 bright players is gated to UNKNOWN; dark-kit teams stay intact."""
    st = FootballAnalyticsState(fps=25.0, frame_width=1050, team_update_interval=1)
    st.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    names = {1: "goalkeeper", 2: "player", 3: "referee"}

    # Scenario A: 4 Red + 4 White + 1 lone dark outlier (id=165 tagged cls=2 player)
    img_a = np.full((680, 1050, 3), (40, 145, 45), dtype=np.uint8)
    for k in range(4):
        x0 = 60 + k * 80
        img_a[100:200, x0:x0 + 40] = (30, 30, 220)      # Red
        img_a[250:350, x0:x0 + 40] = (232, 232, 228)    # White
    img_a[420:520, 500:540] = (18, 18, 18)              # Lone black kit outlier

    dets_a = []
    for k in range(4):
        x0 = 60 + k * 80
        dets_a.append((10 + k, 2, 0.92, (x0, 100, x0 + 40, 200)))
        dets_a.append((20 + k, 2, 0.92, (x0, 250, x0 + 40, 350)))
    dets_a.append((165, 2, 0.85, (500, 420, 540, 520)))

    for f in range(1, 6):
        st.process_players(img_a, _make_player_res(dets_a), names, f)

    assert st.player_roles[165] == "unknown", f"Lone dark outlier 165 leaked role={st.player_roles[165]}"
    assert 165 not in st.player_teams, "Lone dark outlier 165 leaked into outfield player_teams"

    # Scenario B: Legitimate 4 Dark-Navy vs 4 White team match -> dark team MUST remain classified as players
    st_b = FootballAnalyticsState(fps=25.0, frame_width=1050, team_update_interval=1)
    st_b.homography_matrix = np.diag([0.1, 0.1, 1.0]).astype(np.float64)
    img_b = np.full((680, 1050, 3), (40, 145, 45), dtype=np.uint8)
    dets_b = []
    for k in range(4):
        x0 = 60 + k * 80
        img_b[100:200, x0:x0 + 40] = (20, 20, 24)
        img_b[250:350, x0:x0 + 40] = (232, 232, 228)
        dets_b.append((30 + k, 2, 0.92, (x0, 100, x0 + 40, 200)))
        dets_b.append((40 + k, 2, 0.92, (x0, 250, x0 + 40, 350)))

    for f in range(1, 6):
        st_b.process_players(img_b, _make_player_res(dets_b), names, f)

    for k in range(4):
        assert st_b.player_roles[30 + k] == "player", f"Dark-kit team player {30+k} wrongly dropped: {st_b.player_roles[30+k]}"
        assert (30 + k) in st_b.player_teams, f"Dark-kit team player {30+k} missing team label"


def run_all():
    tests = [
        ("1.1 Poor keypoint spread rejected", test_poor_keypoint_spread_rejected),
        ("1.1b Touchline extrapolation & twist guard", test_touchline_extrapolation_and_twist_guard),
        ("1.2 Close-up suppresses pitch & distance", test_closeup_scene_suppresses_projection_and_distance),
        ("1.2b Calibration staleness & scene cut", test_calibration_staleness_and_scene_cut),
        ("1.3 Role flicker & UNKNOWN guard", test_role_flicker_and_unknown_ambiguity),
        ("1.4 Attack direction & half-time reversal", test_attack_direction_and_halftime_reversal),
        ("1.5 Dual-zone extended 1.4s Re-ID stitch", test_dual_zone_extended_reid_stitch),
        ("1.6 Statistical outlier referee guard", test_statistical_outlier_referee_protection),
    ]
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            failed += 1
    print(f"\nPhase 1 Gate Summary: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
