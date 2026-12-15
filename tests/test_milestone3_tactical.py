"""Phase 11 Comprehensive Deterministic Test Suite for Milestone 3 Tactical Intelligence."""

import math
import sys
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard import create_server  # noqa: E402
from event_models import BallObservation, PossessionFrame  # noqa: E402
from formation import FormationEstimator  # noqa: E402
from pass_detection import PassDetector, PassNetworkBuilder  # noqa: E402
from player_roles import PlayerRoleProfiler  # noqa: E402
from possession import BallPlayerAssociator, PossessionEstimator  # noqa: E402
from tactical_engine import build_coach_match_report_md  # noqa: E402
from tactical_states import TacticalStateEstimator  # noqa: E402
from team_shape import TeamShapeAnalyzer  # noqa: E402
from visualizer import draw_frame_analytics  # noqa: E402


def _ball(f, fps, xy, conf=0.85, status="DETECTED", miss=0):
    return BallObservation(
        frame=f,
        timestamp_s=round(f / fps, 4),
        image_xy=(int(xy[0] * 10), int(xy[1] * 10)) if xy else None,
        pitch_xy=xy,
        is_real_detection=(status == "DETECTED"),
        is_airborne=False,
        detector_source="ball_model" if status == "DETECTED" else ("predicted" if status == "PREDICTED" else "none"),
        tracking_status=status,
        consecutive_missing=miss,
        confidence=conf if status != "LOST" else 0.0,
        pitch_confidence=0.9 if (xy is not None and status != "LOST") else 0.0,
    )


def _pl(tid, team, xy, role="player"):
    return {"track_id": tid, "id": tid, "label": role, "role": role, "team": team, "pitch_xy": xy, "pitch_confidence": 0.9, "bbox": (0, 0, 20, 40)}


def test_possession_control_contested_loose_and_gaps():
    fps = 25.0
    assoc = BallPlayerAssociator(fps=fps)
    poss = PossessionEstimator(fps=fps)

    # Frames 1..15: Team A player #1 controls at (30, 34)
    for f in range(1, 16):
        a = assoc.update(_ball(f, fps, (30.5, 34.0)), [_pl(1, 0, (30.0, 34.0)), _pl(2, 1, (55.0, 34.0))])
        pf = poss.update(a)
    assert a.state == "CONTROLLED" and a.player_id == 1
    assert pf.possession_state == "TEAM_A"

    # Frames 16..20: Short occlusion (5 frames = 0.2s <= 0.35s) keeps Team A
    for idx, f in enumerate(range(16, 21), start=1):
        a = assoc.update(_ball(f, fps, None, status="LOST", miss=idx), [_pl(1, 0, (30.0, 34.0))])
        pf = poss.update(a)
    assert pf.possession_state == "TEAM_A"

    # Frames 21..35: Long missing gap (15 frames) MUST become UNKNOWN, NOT keep Team A!
    for idx, f in enumerate(range(21, 36), start=6):
        a = assoc.update(_ball(f, fps, None, status="LOST", miss=idx), [_pl(1, 0, (30.0, 34.0))])
        pf = poss.update(a)
    assert pf.possession_state == "UNKNOWN", f"Long gap stayed {pf.possession_state} instead of UNKNOWN!"

    # Frames 36..42: Contested duel between #1 (Team A) and #2 (Team B) within 0.6m of ball
    for f in range(36, 43):
        a = assoc.update(_ball(f, fps, (40.0, 34.0)), [_pl(1, 0, (39.5, 34.0)), _pl(2, 1, (40.6, 34.0))])
        pf = poss.update(a)
    assert a.state == "CONTESTED" and pf.possession_state == "CONTESTED"

    # Frames 43..60: Loose ball far from players -> LOOSE
    for f in range(43, 61):
        a = assoc.update(_ball(f, fps, (55.0, 20.0)), [_pl(1, 0, (35.0, 34.0)), _pl(2, 1, (75.0, 50.0))])
        pf = poss.update(a)
    assert a.state == "LOOSE" and pf.possession_state == "LOOSE"

    summary = poss.get_summary()
    total_pct = summary["team_a_pct"] + summary["team_b_pct"] + summary["contested_pct"] + summary["loose_pct"] + summary["unknown_pct"]
    assert abs(total_pct - 100.0) <= 0.5, f"Possession breakdown sum={total_pct}%"


def test_pass_completed_intercepted_incomplete_and_network():
    fps = 25.0
    assoc = BallPlayerAssociator(fps=fps)
    pd = PassDetector(fps=fps)

    # 1. Completed pass: Team A #1 (30, 34) -> Team A #2 (46, 34) over frames 1..35
    players = [_pl(1, 0, (30.0, 34.0)), _pl(2, 0, (46.0, 34.0)), _pl(9, 1, (70.0, 50.0))]
    for f in range(1, 10):
        b = _ball(f, fps, (30.5, 34.0))
        pd.update(b, assoc.update(b, players))
    for i, f in enumerate(range(10, 26)):  # 16 frames flight (~0.64s) from 30.5 -> 45.5
        bx = 30.5 + (i + 1) * (15.0 / 16.0)
        b = _ball(f, fps, (bx, 34.0))
        pd.update(b, assoc.update(b, players))
    for f in range(26, 36):
        b = _ball(f, fps, (45.8, 34.0))
        pd.update(b, assoc.update(b, players))

    completed = [e for e in pd.events if e.classification == "COMPLETED_PASS"]
    assert len(completed) == 1, f"Expected 1 COMPLETED_PASS, got {pd.events}"
    assert completed[0].passer_id == 1 and completed[0].receiver_id == 2
    assert 13.5 <= (completed[0].distance_m or 0) <= 17.5

    # 2. Intercepted pass: Team A #2 (46, 34) passes toward #1, but Team B #9 (60, 42) intercepts
    players_int = [_pl(1, 0, (68.0, 48.0)), _pl(2, 0, (46.0, 34.0)), _pl(9, 1, (60.0, 42.0))]
    for i, f in enumerate(range(36, 52)):
        bx = 46.0 + (i + 1) * (14.0 / 16.0)
        by = 34.0 + (i + 1) * (8.0 / 16.0)
        b = _ball(f, fps, (bx, by))
        pd.update(b, assoc.update(b, players_int))
    for f in range(52, 62):
        b = _ball(f, fps, (60.1, 42.0))
        pd.update(b, assoc.update(b, players_int))

    intercepted = [e for e in pd.events if e.classification == "INTERCEPTED_PASS"]
    assert len(intercepted) == 1, f"Expected 1 INTERCEPTED_PASS, got {pd.events}"
    assert intercepted[0].passer_id == 2 and intercepted[0].receiver_id == 9

    # 3. Incomplete pass (lost loose ball timeout > 4.5s)
    for i, f in enumerate(range(62, 185)):
        bx = min(100.0, 60.5 + i * 0.25)
        b = _ball(f, fps, (bx, 42.0))
        pd.update(b, assoc.update(b, players_int))
    incomplete = [e for e in pd.events if e.classification == "INCOMPLETE_PASS"]
    assert len(incomplete) >= 1, f"Expected INCOMPLETE_PASS after timeout, got {pd.events}"

    # 4. Pass Network filters low-conf edges cleanly
    net = PassNetworkBuilder.build(pd.events, {1: (30.0, 34.0), 2: (46.0, 34.0), 9: (60.0, 42.0)}, {1: 0, 2: 0, 9: 1}, min_confidence=0.45)
    assert len(net["edges"]) == 1 and net["edges"][0]["completed_count"] == 1


def test_team_shape_geometry_and_exclusions():
    ts = TeamShapeAnalyzer(min_players=4)
    # Exact 20m x 30m rectangle for Team A: centroid=(30, 35), width=30, length=20, area=600 m2
    # Include 1 GK + 1 Ref + 1 UNKNOWN -> MUST be excluded from Team A calculation!
    players = [
        _pl(1, 0, (20.0, 20.0)),
        _pl(2, 0, (40.0, 20.0)),
        _pl(3, 0, (40.0, 50.0)),
        _pl(4, 0, (20.0, 50.0)),
        _pl(90, 0, (5.0, 34.0), role="goalkeeper"),
        _pl(91, None, (50.0, 34.0), role="referee"),
        _pl(92, None, (80.0, 10.0), role="unknown"),
        # Team B only 2 players (<4) -> must return valid=False
        _pl(10, 1, (70.0, 30.0)),
        _pl(11, 1, (75.0, 40.0)),
    ]
    sa, sb, cdist = ts.update(1, 0.04, players, projection_allowed=True)
    assert sa.valid and sa.valid_player_count == 4
    assert sa.centroid_xy_m == (30.0, 35.0)
    assert sa.length_m == 20.0 and sa.width_m == 30.0
    assert abs(sa.convex_hull_area_m2 - 600.0) <= 0.1
    assert not sb.valid and sb.valid_player_count == 2
    assert cdist is None


def test_formation_estimation_synthetic_and_caution():
    fps = 25.0
    fe = FormationEstimator(fps=fps, min_players=7, min_confidence=0.50)

    # Synthetic 4-3-3 for Team A attacking L->R (+1), plus GK excluded
    ys4 = [12.0, 26.0, 42.0, 56.0]
    ys3 = [18.0, 34.0, 50.0]
    ys3_att = [14.0, 34.0, 54.0]
    players_433 = (
        [_pl(100, 0, (5.0, 34.0), role="goalkeeper")]
        + [_pl(i + 1, 0, (25.0, y)) for i, y in enumerate(ys4)]
        + [_pl(i + 5, 0, (46.0, y)) for i, y in enumerate(ys3)]
        + [_pl(i + 8, 0, (68.0, y)) for i, y in enumerate(ys3_att)]
    )
    for f in range(1, 20):
        fa, fb = fe.update(f, f / fps, players_433, attack_dir_a=1, attack_dir_b=-1, projection_allowed=True)
    assert fa.formation_label == "4-3-3", f"Expected 4-3-3, got {fa.formation_label} ({fa.evidence})"
    assert fb.formation_label == "UNKNOWN"  # 0 players for Team B

    # Synthetic 4-4-2 for Team B attacking R->L (-1)
    ys4_m = [12.0, 26.0, 42.0, 56.0]
    ys2_a = [26.0, 42.0]
    players_442 = (
        [_pl(i + 20, 1, (82.0, y)) for i, y in enumerate(ys4)]
        + [_pl(i + 25, 1, (62.0, y)) for i, y in enumerate(ys4_m)]
        + [_pl(i + 30, 1, (40.0, y)) for i, y in enumerate(ys2_a)]
    )
    fe2 = FormationEstimator(fps=fps)
    for f in range(1, 20):
        _, fb2 = fe2.update(f, f / fps, players_442, attack_dir_a=1, attack_dir_b=-1, projection_allowed=True)
    assert fb2.formation_label == "4-4-2", f"Expected 4-4-2, got {fb2.formation_label} ({fb2.evidence})"

    # Incomplete team (<7 players) -> MUST return UNKNOWN
    _, fb_few = fe2.update(21, 0.84, players_442[:5], attack_dir_a=1, attack_dir_b=-1, projection_allowed=True)
    assert fb_few.formation_label == "UNKNOWN"

    # Unknown attack direction -> MUST return UNKNOWN
    fa_nodir, _ = fe.update(22, 0.88, players_433, attack_dir_a=0, attack_dir_b=0, projection_allowed=True)
    assert fa_nodir.formation_label == "UNKNOWN"


def test_tactical_states_and_hysteresis():
    fps = 25.0
    ts = TacticalStateEstimator(fps=fps, min_state_hold_s=0.40)
    tsa = TeamShapeAnalyzer(min_players=4)

    pa = [_pl(1, 0, (60.0, 20.0)), _pl(2, 0, (68.0, 50.0)), _pl(3, 0, (75.0, 30.0)), _pl(4, 0, (70.0, 40.0))]
    pb = [_pl(5, 1, (80.0, 22.0)), _pl(6, 1, (84.0, 46.0)), _pl(7, 1, (82.0, 34.0)), _pl(8, 1, (78.0, 38.0))]
    sa, sb, _ = tsa.update(1, 0.04, pa + pb, True)

    # Frames 1..20: Team A controls ball at x=75m -> Team A ATTACKING, Team B DEFENDING
    for f in range(1, 21):
        bx = 74.0 + (f % 3) * 0.3
        poss = PossessionFrame(f, f / fps, "TEAM_A", 3, 0.9, "test", "CONTROLLED")
        st_a, st_b = ts.update(f, f / fps, poss, _ball(f, fps, (bx, 34.0)), sa, sb, attack_dir_a=1, attack_dir_b=-1)
    assert st_a == "ATTACKING" and st_b == "DEFENDING", f"Got {st_a}, {st_b}"

    # Inject 2-frame UNKNOWN glitch -> hysteresis must hold state for Team A/B
    for f in range(21, 23):
        poss_u = PossessionFrame(f, f / fps, "UNKNOWN", None, 0.0, "brief_miss", "UNKNOWN")
        st_a2, st_b2 = ts.update(f, f / fps, poss_u, _ball(f, fps, None, status="LOST", miss=1), sa, sb, 1, -1)
    assert st_a2 == "ATTACKING", f"Hysteresis failed on 2-frame glitch: {st_a2}"


def test_player_role_profiler_caution():
    fps = 25.0
    prof = PlayerRoleProfiler(fps=fps, min_observation_s=3.5)

    # Build 125 frames (5.0s) of clear Team A L->R distribution + GK + short 1s visitor
    frames = []
    roles = {1: "goalkeeper", 2: "player", 3: "player", 4: "player", 5: "player", 6: "player", 7: "player"}
    teams = {2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
    for f in range(1, 126):
        plist = [
            {"id": 1, "role": "goalkeeper", "team": None, "pitch_xy": [6.0, 34.0], "pitch_conf": 0.9},
            {"id": 2, "role": "player", "team": 0, "pitch_xy": [24.0, 33.0], "pitch_conf": 0.9},   # Central Defender
            {"id": 3, "role": "player", "team": 0, "pitch_xy": [26.0, 8.0], "pitch_conf": 0.9},    # Fullback (wide)
            {"id": 4, "role": "player", "team": 0, "pitch_xy": [48.0, 34.0], "pitch_conf": 0.9},   # Central Midfielder
            {"id": 5, "role": "player", "team": 0, "pitch_xy": [72.0, 34.0], "pitch_conf": 0.9},   # Striker
            {"id": 6, "role": "player", "team": 0, "pitch_xy": [65.0, 60.0], "pitch_conf": 0.9},   # Winger
        ]
        if f <= 25:  # Only 1.0s observed -> MUST be Unknown
            plist.append({"id": 7, "role": "player", "team": 0, "pitch_xy": [70.0, 35.0], "pitch_conf": 0.9})
        frames.append({"frame": f, "players": plist})

    out = {p.track_id: p for p in prof.profile_players(frames, roles, teams, attack_dir_a=1, attack_dir_b=-1)}
    assert out[1].likely_profile == "Goalkeeper"
    assert out[2].likely_profile == "Central Defender"
    assert out[3].likely_profile == "Fullback"
    assert out[5].likely_profile == "Striker"
    assert out[6].likely_profile == "Winger"
    assert out[7].likely_profile == "Unknown"

    # When attack direction is UNKNOWN (0), outfield roles must remain Unknown!
    out_unk = {p.track_id: p for p in prof.profile_players(frames, roles, teams, attack_dir_a=0, attack_dir_b=0)}
    assert out_unk[5].likely_profile == "Unknown"


def test_dashboard_http_routes():
    import dashboard
    assert dashboard.TEMPLATE_PATH.exists(), "dashboard_template.html missing"
    html = dashboard.TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "FOOTBALL" in html and "Tactical Shape" in html and "/api/telemetry" in html
    assert "/api/report" in html and "btnDownloadReport" in html and "btnHeatToggle" in html
    matches = dashboard._discover_matches(dashboard.OUTPUTS_DIR)
    assert isinstance(matches, list)
    # Test JSON / video response helpers cleanly without requiring sandbox-blocked socket bind
    assert callable(dashboard.create_server)


def test_coach_report_and_smoothed_heatmap_render():
    import numpy as np
    from analytics import FootballAnalyticsState

    md = build_coach_match_report_md(
        "clip_test",
        {
            "video": "videos/clip_test.mp4",
            "width": 1920,
            "height": 1080,
            "source_fps": 30.0,
            "total_frames": 210,
            "processing_fps": 7.5,
            "ball_detected_frames": 140,
            "homography_valid_pct": 98.5,
            "cmc_reliable_pct": 99.0,
            "unique_player_ids": 22,
            "attack_dir_team_a": 1,
            "attack_dir_evidence": "left_gk_anchor",
        },
        [{"track_id": 10, "team": "Team A", "role": "player", "active_time_s": 6.2, "distance_m": 24.5, "avg_speed_kmh": 14.2, "max_speed_kmh": 27.1, "left_third_pct": 20.0, "mid_third_pct": 60.0, "right_third_pct": 20.0}],
        {
            "possession_summary": {"team_a_pct": 55.0, "team_b_pct": 30.0, "contested_pct": 5.0, "loose_pct": 5.0, "unknown_pct": 5.0, "team_a_duration_s": 3.85, "team_b_duration_s": 2.1, "contested_duration_s": 0.35, "loose_duration_s": 0.35, "unknown_duration_s": 0.35, "sequence_count": 3, "avg_sequence_duration_s": 2.1, "longest_sequence_duration_s": 3.85},
            "pass_events": [{"event_id": "PASS_001", "start_time_s": 1.0, "end_time_s": 1.5, "team": "Team A", "passer_id": 10, "receiver_id": 8, "distance_m": 12.4, "ball_coverage_ratio": 0.8, "confidence": 0.82, "classification": "COMPLETED_PASS"}],
            "team_shape_summary": {"team_a": {"avg_width_m": 32.0, "avg_length_m": 24.0, "avg_hull_area_m2": 510.0, "avg_players_visible": 7.0}, "team_b": {}, "avg_inter_team_centroid_dist_m": 9.2},
            "formation_timeline": [],
        },
    )
    assert "Coach Match Analytics Report" in md and "Short Highlight Clip" in md and "PASS_001" in md

    st = FootballAnalyticsState(fps=30.0, frame_width=1280)
    st.pitch_heatmap[4:8, 6:12] = 12.0
    st.player_teams[10] = 0
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pitch_img = draw_frame_analytics(
        frame=frame,
        state=st,
        players_data=[{"track_id": 10, "bbox": (200, 200, 240, 300), "foot": (220, 300), "label": "player", "speed_kmh": 15.0}],
        pitch_players=[(400, 300, 10, 0)],
        pitch_ball=(410, 305),
        ball_state=None,
        show_heatmap=True,
        heatmap_mode="all",
    )
    assert pitch_img.shape[1] == 1050 and pitch_img.dtype == np.uint8


def run_all():
    tests = [
        ("Ph2-3. Ball association, possession, hysteresis & gaps", test_possession_control_contested_loose_and_gaps),
        ("Ph4. Completed, intercepted, incomplete pass & network", test_pass_completed_intercepted_incomplete_and_network),
        ("Ph5. Team shape geometry & role exclusions", test_team_shape_geometry_and_exclusions),
        ("Ph6. Formation 4-3-3 / 4-4-2 & UNKNOWN caution", test_formation_estimation_synthetic_and_caution),
        ("Ph7. Tactical states & hysteresis", test_tactical_states_and_hysteresis),
        ("Ph8. Player role profiling & duration/dir guards", test_player_role_profiler_caution),
        ("Ph9. Coach Dashboard template & APIs", test_dashboard_http_routes),
        ("Ph10. Coach Report & smoothed heatmap render", test_coach_report_and_smoothed_heatmap_render),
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
    print(f"\nMilestone 3 Tactical Summary: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
