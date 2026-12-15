"""Optimized, broadcast-clean OpenCV drawing routines for main view and tactical mini-pitch."""

import cv2
import numpy as np

from analytics import BallState, FootballAnalyticsState
from perf_monitor import PerformanceMonitor
from pitch_map import create_pitch


TEAM_COLORS = {
    -3: (155, 160, 170), # Unknown role (Neutral Grey)
    -2: (220, 225, 230), # Referee (Neutral Silver/White)
    -1: (0, 200, 255),   # Goalkeeper (Amber/Gold)
    0: (255, 110, 40),   # Team A (Crisp BGR Blue)
    1: (60, 70, 255),    # Team B (Crisp BGR Red)
}
UNASSIGNED_COLOR = (80, 230, 120)
TARGET_RING_COLOR = (255, 0, 255)


def _blend_panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    """Draw a fast ROI-only dark translucent panel without copying the full frame."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    roi[:] = roi >> 1
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 100, 110), 1)


def _draw_tapered_trail(
    frame: np.ndarray,
    points_seq,
    tail_color: tuple[int, int, int],
    head_color: tuple[int, int, int],
    min_thick: int,
    max_thick: int,
):
    """Draw a smooth tapering gradient trail, cleanly breaking at None gaps."""
    segments: list[list[tuple[int, int]]] = []
    cur: list[tuple[int, int]] = []
    for item in points_seq:
        if item is None:
            if len(cur) >= 2:
                segments.append(cur)
            cur = []
        else:
            # Support both (x, y) and (x, y, is_real) tuples
            cur.append((int(item[0]), int(item[1])))
    if len(cur) >= 2:
        segments.append(cur)

    if not segments:
        return

    n_bands = 4
    for seg in segments:
        n = len(seg)
        if n < 2:
            continue
        for b in range(n_bands):
            s_idx = int(b * (n - 1) / n_bands)
            e_idx = int((b + 1) * (n - 1) / n_bands) + 1
            sub = seg[s_idx:e_idx]
            if len(sub) < 2:
                continue
            t = (b + 1) / n_bands
            color = (
                int(tail_color[0] + (head_color[0] - tail_color[0]) * t),
                int(tail_color[1] + (head_color[1] - tail_color[1]) * t),
                int(tail_color[2] + (head_color[2] - tail_color[2]) * t),
            )
            thick = max(1, int(round(min_thick + (max_thick - min_thick) * t)))
            pts = np.asarray(sub, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=thick, lineType=cv2.LINE_AA)


def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    accent_color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
):
    """Draw crisp text inside a compact dark pill above a bounding box."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad_x = max(4, int(6 * font_scale))
    pad_y = max(3, int(4 * font_scale))
    px1 = max(0, x)
    py2 = max(th + pad_y * 2, y)
    py1 = py2 - th - pad_y * 2
    px2 = min(frame.shape[1] - 1, px1 + tw + pad_x * 2)

    cv2.rectangle(frame, (px1, py1), (px2, py2), (24, 28, 34), -1)
    cv2.rectangle(frame, (px1, py1), (px1 + max(2, int(3 * font_scale)), py2), accent_color, -1)
    cv2.putText(
        frame,
        text,
        (px1 + pad_x + 2, py2 - pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )


def draw_frame_analytics(
    frame: np.ndarray,
    state: FootballAnalyticsState,
    players_data: list[dict],
    pitch_players: list[tuple[int, int, int, int | None]],
    pitch_ball: tuple[int, int] | None,
    ball_state: BallState | None,
    perf_monitor: PerformanceMonitor | None = None,
    show_heatmap: bool = True,
    heatmap_mode: str = "all",
    show_kp_labels: bool = False,
    mode_label: str | None = None,
    tactical_out=None,
    show_team_shape: bool = True,
) -> np.ndarray:
    """Annotate the main frame in-place and return the rendered 2D mini-pitch."""
    frame_h, frame_w = frame.shape[:2]
    scale = max(0.45, frame_h / 1080.0 * 0.5)
    box_thick = 2 if frame_h <= 1200 else 3
    text_thick = 1 if frame_h <= 1200 else 2

    # 1. Pitch keypoints (subtle dots; optional ID labels toggled via [K])
    kp_r = 4 if frame_h <= 1200 else 6
    for kp_id, kx, ky in state.last_keypoints_vis:
        cv2.circle(frame, (kx, ky), kp_r, (0, 230, 110), -1, lineType=cv2.LINE_AA)
        if show_kp_labels:
            cv2.putText(
                frame,
                f"KP{kp_id}",
                (kx + 8, ky),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.85,
                (0, 230, 110),
                text_thick,
                cv2.LINE_AA,
            )

    # 2. Target player movement trail (grounded at feet)
    target_path = state.player_paths.get(state.target_id)
    if target_path is not None and len(target_path) >= 2:
        _draw_tapered_trail(
            frame,
            target_path,
            tail_color=(160, 40, 220),
            head_color=(255, 220, 60),
            min_thick=max(2, box_thick),
            max_thick=max(4, box_thick * 2 + 1),
        )

    # 3. Ball trajectory (confirmed detections only) + real vs predicted marker
    if len(state.ball_path) >= 2:
        _draw_tapered_trail(
            frame,
            state.ball_path,
            tail_color=(0, 140, 255),
            head_color=(80, 255, 255),
            min_thick=max(2, box_thick),
            max_thick=max(5, box_thick * 2 + 2),
        )

    if ball_state is not None:
        if ball_state.is_real_detection and ball_state.bbox is not None and ball_state.image_pos is not None:
            bx1, by1, bx2, by2 = ball_state.bbox
            bcx, bcy = ball_state.image_pos
            radius = max(12 if frame_h <= 1200 else 22, (bx2 - bx1) // 2 + 6)
            cv2.circle(frame, (bcx, bcy), radius, (0, 255, 255), box_thick, lineType=cv2.LINE_AA)
            cv2.circle(frame, (bcx, bcy), 4 if frame_h <= 1200 else 6, (255, 255, 255), -1)
            air_tag = " [AIR]" if ball_state.is_airborne else ""
            _draw_label_pill(
                frame,
                f"BALL {ball_state.det_conf:.2f}{air_tag}",
                bx1,
                by1 - 6,
                (0, 235, 255),
                scale * 0.9,
                text_thick,
            )
        elif not ball_state.is_real_detection and ball_state.predicted_image_pos is not None:
            pcx, pcy = ball_state.predicted_image_pos
            prad = 14 if frame_h <= 1200 else 24
            cv2.circle(frame, (pcx, pcy), prad, (255, 210, 60), max(1, box_thick - 1), lineType=cv2.LINE_AA)
            cv2.line(frame, (pcx - 8, pcy), (pcx + 8, pcy), (255, 210, 60), 1)
            cv2.line(frame, (pcx, pcy - 8), (pcx, pcy + 8), (255, 210, 60), 1)
            _draw_label_pill(
                frame,
                f"PRED {ball_state.confidence:.2f}",
                pcx - prad,
                pcy - prad - 4,
                (255, 190, 40),
                scale * 0.8,
                text_thick,
            )

    # 4. Players: ground ring + clean box + compact dark pill label
    ctrl_id = (
        tactical_out.association.player_id
        if (tactical_out is not None and tactical_out.association.state == "CONTROLLED")
        else None
    )
    for p_info in players_data:
        tid = p_info["track_id"]
        x1, y1, x2, y2 = p_info["bbox"]
        fx, fy = p_info["foot"]
        role = p_info["label"]

        is_gk = role == "goalkeeper"
        is_ref = role == "referee"
        is_unk = role == "unknown"
        team_id = -1 if is_gk else (-2 if is_ref else (-3 if is_unk else state.player_teams.get(tid)))
        box_color = TEAM_COLORS.get(team_id, UNASSIGNED_COLOR)
        is_target = tid == state.target_id
        is_ctrl = ctrl_id is not None and tid == ctrl_id

        ew = max(12, (x2 - x1) // 2)
        eh = max(5, ew // 3)
        if is_ctrl:
            cv2.ellipse(
                frame,
                (fx, fy),
                (ew + 5, eh + 3),
                0,
                0,
                360,
                (0, 235, 255),
                max(2, box_thick),
                lineType=cv2.LINE_AA,
            )
        cv2.ellipse(
            frame,
            (fx, fy),
            (ew, eh),
            0,
            0,
            360,
            TARGET_RING_COLOR if is_target else box_color,
            box_thick,
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, max(1, box_thick - 1))

        spd = p_info.get("speed_kmh", 0.0)
        if is_target:
            label_str = f"TARGET #{tid} {spd:.1f}km/h"
        elif is_gk:
            label_str = f"GK #{tid}"
        elif is_ref:
            label_str = f"REF #{tid}"
        elif is_unk:
            label_str = f"UNK #{tid}"
        else:
            team_tag = "A" if team_id == 0 else ("B" if team_id == 1 else "?")
            label_str = f"{team_tag} #{tid}" + (f" {spd:.0f}" if spd >= 12.0 else "")
        _draw_label_pill(
            frame,
            label_str,
            x1,
            y1 - 4,
            TARGET_RING_COLOR if is_target else box_color,
            scale * 0.85,
            text_thick,
        )

    # 5. Sleek bottom-left HUD card (keeps top-left broadcast scoreboard clear)
    hud_w = int(frame_w * 0.37)
    hud_h = int(frame_h * 0.145)
    hx1 = int(frame_w * 0.015)
    hy2 = frame_h - int(frame_h * 0.025)
    hy1 = hy2 - hud_h
    _blend_panel(frame, hx1, hy1, hx1 + hud_w, hy2)

    line_h = max(20, hud_h // 4)
    tx = hx1 + int(hud_w * 0.03)
    ty = hy1 + line_h

    h_ok = state.homography_matrix is not None
    det_pct = (
        (state.ball_detected_frames / state.total_frames * 100.0)
        if state.total_frames > 0
        else 0.0
    )

    if perf_monitor is not None and perf_monitor.measured_frames > 0:
        snap = perf_monitor.last_snapshot
        line1 = (
            f"Video: {perf_monitor.source_fps:.0f} FPS | "
            f"Proc: {perf_monitor.current_fps:.1f} FPS (Avg {perf_monitor.average_fps:.1f})"
        )
        line2 = (
            f"Frame {perf_monitor.total_frames} | "
            f"{'CUDA' if perf_monitor.cuda_available else 'CPU'} "
            f"{'FP16' if perf_monitor.use_fp16 else 'FP32'} | "
            f"{snap['total_ms']:.0f}ms (P:{snap['player_ms']:.0f} B:{snap['ball_ms']:.0f} K:{snap['pitch_ms']:.0f})"
        )
    else:
        line1 = f"Video: {state.fps:.0f} FPS | Warming up..."
        line2 = f"Frame {state.total_frames}"

    cmc = state.last_cmc_result
    cmc_txt = (
        "CUT"
        if (cmc and cmc.is_camera_cut)
        else (f"{cmc.source} {cmc.inlier_count}in ({cmc.confidence:.2f})" if cmc else "init")
    )
    scene_txt = state.last_scene.scene_type if state.last_scene else "WIDE_PITCH"
    if scene_txt in ("CLOSE_UP", "INSUFFICIENT_PITCH", "REPLAY_OR_OTHER"):
        line3 = f"{scene_txt} (PITCH OFF) | CMC: {cmc_txt} | Ball: {det_pct:.0f}%"
    else:
        line3 = f"{state.homography_status} | CMC: {cmc_txt} | Ball: {det_pct:.0f}%"
    line4 = mode_label if mode_label is not None else "[H] Heatmap  [S] Shape  [K] KP Labels  [P] Pause  [ESC] Quit"

    hud_font = scale * 0.82
    cv2.putText(frame, line1, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, hud_font, (240, 248, 255), text_thick, cv2.LINE_AA)
    cv2.putText(frame, line2, (tx, ty + line_h), cv2.FONT_HERSHEY_SIMPLEX, hud_font * 0.9, (190, 225, 255), text_thick, cv2.LINE_AA)
    cv2.putText(
        frame,
        line3,
        (tx, ty + line_h * 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        hud_font * 0.86,
        (110, 245, 160) if h_ok else (0, 190, 255),
        text_thick,
        cv2.LINE_AA,
    )
    line4_color = (0, 200, 255) if mode_label is not None else (180, 190, 200)
    cv2.putText(frame, line4, (tx, ty + line_h * 3), cv2.FONT_HERSHEY_SIMPLEX, hud_font * 0.76, line4_color, text_thick, cv2.LINE_AA)

    # 6. Upgraded Tactical 2D Mini-Pitch (all / team A / team B heatmap + pitch-space ball trail)
    pitch_canvas = create_pitch()

    hm_grid = None
    if show_heatmap and heatmap_mode != "off":
        if heatmap_mode == "team_a":
            hm_grid = state.pitch_heatmap_team_a
        elif heatmap_mode == "team_b":
            hm_grid = state.pitch_heatmap_team_b
        else:
            hm_grid = state.pitch_heatmap

    if hm_grid is not None:
        hm_s = cv2.GaussianBlur(hm_grid.astype(np.float32), (3, 3), 0.9)
        max_val = float(hm_s.max())
        if max_val > 0.12:
            norm = np.clip(np.sqrt(hm_s / max(max_val, 1.2)) * 255.0, 0, 255).astype(np.uint8)
            # Build smoothed glow at compact 1/4 pitch size then integer-blend only inside active ROI
            rw, rh = 262, 170
            heat_sm = cv2.resize(norm, (rw, rh), interpolation=cv2.INTER_LINEAR)
            nz_y, nz_x = np.nonzero(heat_sm > 34)
            if nz_y.size > 0:
                sx1, sx2 = max(0, int(nz_x.min()) - 1), min(rw, int(nz_x.max()) + 2)
                sy1, sy2 = max(0, int(nz_y.min()) - 1), min(rh, int(nz_y.max()) + 2)
                dx1 = int(sx1 * 1050 / rw)
                dy1 = int(sy1 * 680 / rh)
                dx2 = min(1050, int(sx2 * 1050 / rw) + 1)
                dy2 = min(680, int(sy2 * 680 / rh) + 1)
                if dx2 > dx1 and dy2 > dy1:
                    sub_norm = heat_sm[sy1:sy2, sx1:sx2]
                    sub_color = cv2.applyColorMap(sub_norm, cv2.COLORMAP_INFERNO)
                    alpha_sm = np.clip((sub_norm.astype(np.int32) - 34) * 158 // 221, 0, 158).astype(np.uint8)
                    fg_roi = cv2.resize(sub_color, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_LINEAR).astype(np.uint16)
                    a_roi = cv2.resize(alpha_sm, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_LINEAR).astype(np.uint16)[:, :, None]
                    bg_roi = pitch_canvas[dy1:dy2, dx1:dx2].astype(np.uint16)
                    pitch_canvas[dy1:dy2, dx1:dx2] = ((bg_roi * (256 - a_roi) + fg_roi * a_roi) >> 8).astype(np.uint8)

    # Draw pitch-space ground ball trail & optional Team Shape hulls/centroids on Mini-Pitch
    if show_team_shape and tactical_out is not None:
        def _m2px(pt_xy: tuple[float, float]) -> tuple[int, int]:
            return (
                int(20.0 + float(pt_xy[0]) * (1010.0 / 105.0)),
                int(20.0 + float(pt_xy[1]) * (640.0 / 68.0)),
            )

        for shp, color in ((tactical_out.shape_a, TEAM_COLORS[0]), (tactical_out.shape_b, TEAM_COLORS[1])):
            if not shp.valid:
                continue
            if len(shp.hull_vertices_m) >= 3:
                poly = np.asarray([_m2px(v) for v in shp.hull_vertices_m], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(pitch_canvas, [poly], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
            if shp.centroid_xy_m is not None:
                cx, cy = _m2px(shp.centroid_xy_m)
                cv2.drawMarker(pitch_canvas, (cx, cy), color, markerType=cv2.MARKER_DIAMOND, markerSize=11, thickness=2, line_type=cv2.LINE_AA)

        if (
            tactical_out.shape_a.valid
            and tactical_out.shape_b.valid
            and tactical_out.shape_a.centroid_xy_m is not None
            and tactical_out.shape_b.centroid_xy_m is not None
        ):
            ca = _m2px(tactical_out.shape_a.centroid_xy_m)
            cb = _m2px(tactical_out.shape_b.centroid_xy_m)
            cv2.line(pitch_canvas, ca, cb, (200, 210, 220), 1, cv2.LINE_AA)

    if len(state.ball_pitch_path) >= 2:
        pts_mp = [
            (int(20.0 + px * (1010.0 / 105.0)), int(20.0 + py * (640.0 / 68.0)))
            for px, py in state.ball_pitch_path
        ]
        arr_mp = np.asarray(pts_mp, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(pitch_canvas, [arr_mp], isClosed=False, color=(0, 230, 255), thickness=2, lineType=cv2.LINE_AA)

    team_a_count = 0
    team_b_count = 0
    for draw_x, draw_y, tid, team_id in pitch_players:
        if team_id == 0:
            team_a_count += 1
        elif team_id == 1:
            team_b_count += 1
        dot_color = TEAM_COLORS.get(team_id, (0, 200, 255))
        if tid == state.target_id:
            cv2.circle(pitch_canvas, (draw_x, draw_y), 12, TARGET_RING_COLOR, 2, lineType=cv2.LINE_AA)
        elif ctrl_id is not None and tid == ctrl_id:
            cv2.circle(pitch_canvas, (draw_x, draw_y), 11, (0, 235, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(pitch_canvas, (draw_x, draw_y), 8, dot_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(pitch_canvas, (draw_x, draw_y), 8, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(
            pitch_canvas,
            str(tid),
            (draw_x + 10, draw_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if pitch_ball is not None:
        bx, by = pitch_ball
        if ball_state is not None and ball_state.is_real_detection:
            cv2.circle(pitch_canvas, (bx, by), 7, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(pitch_canvas, (bx, by), 7, (0, 0, 0), 2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(pitch_canvas, (bx, by), 7, (255, 210, 60), 2, lineType=cv2.LINE_AA)

    header_h = 36
    header = np.full((header_h, 1050, 3), (22, 26, 32), dtype=np.uint8)
    scene_ok = state.last_scene is None or state.last_scene.projection_allowed
    if not scene_ok and state.last_scene is not None:
        ball_txt = f"PAUSED ({state.last_scene.scene_type})"
    elif ball_state is not None and ball_state.is_airborne:
        ball_txt = "AIRBORNE (IMG)"
    elif pitch_ball is not None:
        ball_txt = "GROUND" if (ball_state and ball_state.is_real_detection) else "GROUND (PRED)"
    else:
        ball_txt = "LOST"
    hm_txt = heatmap_mode.upper() if show_heatmap else "OFF"
    poss_txt = (
        tactical_out.possession.possession_state
        if tactical_out is not None
        else "N/A"
    )
    cv2.putText(
        header,
        f"MINI-PITCH | A:{team_a_count} B:{team_b_count} | Poss:{poss_txt} | Ball:{ball_txt} | HM[H]:{hm_txt}",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((header, pitch_canvas))


def resize_for_display(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale large frames for fast OpenCV HighGUI rendering without affecting export."""
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame
    new_h = max(1, int(h * (max_width / w)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_LINEAR)
