"""Optimized, broadcast-clean OpenCV drawing routines for main view and tactical mini-pitch."""

import cv2
import numpy as np

from analytics import FootballAnalyticsState
from perf_monitor import PerformanceMonitor
from pitch_map import create_pitch


TEAM_COLORS = {
    0: (255, 110, 40),   # Team A (Crisp BGR Blue)
    1: (60, 70, 255),    # Team B (Crisp BGR Red)
}
UNASSIGNED_COLOR = (80, 230, 120)
TARGET_RING_COLOR = (255, 0, 255)


def _blend_panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.62):
    """Draw a fast ROI-only dark translucent panel without copying the full frame."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    # Fast bit-shift darken in-place (<0.1 ms on 4K)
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
    for pt in points_seq:
        if pt is None:
            if len(cur) >= 2:
                segments.append(cur)
            cur = []
        else:
            cur.append(pt)
    if len(cur) >= 2:
        segments.append(cur)

    if not segments:
        return

    # Flatten active segment drawing in 4 gradient bands for speed + smooth look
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
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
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
    ball_draw_info: tuple[int, int, int, int, float] | None,
    perf_monitor: PerformanceMonitor | None = None,
    show_heatmap: bool = True,
    show_kp_labels: bool = False,
    mode_label: str | None = None,
) -> np.ndarray:
    """Annotate the main frame in-place and return the rendered 2D mini-pitch."""
    frame_h, frame_w = frame.shape[:2]
    scale = max(0.45, frame_h / 1080.0 * 0.5)
    box_thick = 2 if frame_h <= 1200 else 3
    text_thick = 1 if frame_h <= 1200 else 2

    # 1. Pitch keypoints (subtle markers; optional ID labels toggled via [K])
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

    # 2. Target player movement trail (grounded at feet, magenta -> cyan gradient)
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

    # 3. Camera-compensated Ball trajectory (warm gold -> bright yellow-cyan) & ball reticle
    if len(state.ball_path) >= 2:
        _draw_tapered_trail(
            frame,
            state.ball_path,
            tail_color=(0, 140, 255),
            head_color=(80, 255, 255),
            min_thick=max(2, box_thick),
            max_thick=max(5, box_thick * 2 + 2),
        )

    if ball_draw_info is not None:
        bx1, by1, bx2, by2, bconf = ball_draw_info
        bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2
        radius = max(12 if frame_h <= 1200 else 22, (bx2 - bx1) // 2 + 6)
        cv2.circle(frame, (bcx, bcy), radius, (0, 255, 255), box_thick, lineType=cv2.LINE_AA)
        cv2.circle(frame, (bcx, bcy), 4 if frame_h <= 1200 else 6, (255, 255, 255), -1)
        _draw_label_pill(
            frame,
            f"BALL {bconf:.2f}",
            bx1,
            by1 - 6,
            (0, 235, 255),
            scale * 0.9,
            text_thick,
        )

    # 4. Players: ground ring + clean box + compact dark pill label
    for p_info in players_data:
        tid = p_info["track_id"]
        x1, y1, x2, y2 = p_info["bbox"]
        fx, fy = p_info["foot"]

        team_id = state.player_teams.get(tid)
        box_color = TEAM_COLORS.get(team_id, UNASSIGNED_COLOR)
        is_target = tid == state.target_id

        # Ground ellipse at player's feet
        ew = max(12, (x2 - x1) // 2)
        eh = max(5, ew // 3)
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

        team_tag = "A" if team_id == 0 else ("B" if team_id == 1 else "?")
        label_str = f"{team_tag} #{tid}"
        if is_target:
            label_str = f"TARGET #{tid}"
        _draw_label_pill(
            frame,
            label_str,
            x1,
            y1 - 4,
            TARGET_RING_COLOR if is_target else box_color,
            scale * 0.85,
            text_thick,
        )

    # 5. Sleek bottom-left HUD card (keeps top-left broadcast scoreboard completely clear)
    hud_w = int(frame_w * 0.34)
    hud_h = int(frame_h * 0.14)
    hx1 = int(frame_w * 0.015)
    hy2 = frame_h - int(frame_h * 0.025)
    hy1 = hy2 - hud_h
    _blend_panel(frame, hx1, hy1, hx1 + hud_w, hy2, alpha=0.65)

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

    line3 = (
        f"KP: {state.last_valid_kp_count} ({state.homography_status}) | "
        f"Ball Det: {det_pct:.0f}%"
    )
    line4 = (
        mode_label
        if mode_label is not None
        else "[H] Heatmap  [K] KP Labels  [P] Pause  [ESC] Quit"
    )

    hud_font = scale * 0.85
    cv2.putText(frame, line1, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, hud_font, (240, 248, 255), text_thick, cv2.LINE_AA)
    cv2.putText(frame, line2, (tx, ty + line_h), cv2.FONT_HERSHEY_SIMPLEX, hud_font * 0.9, (190, 225, 255), text_thick, cv2.LINE_AA)
    cv2.putText(
        frame,
        line3,
        (tx, ty + line_h * 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        hud_font * 0.9,
        (110, 245, 160) if h_ok else (0, 190, 255),
        text_thick,
        cv2.LINE_AA,
    )
    line4_color = (0, 200, 255) if mode_label is not None else (180, 190, 200)
    cv2.putText(frame, line4, (tx, ty + line_h * 3), cv2.FONT_HERSHEY_SIMPLEX, hud_font * 0.78, line4_color, text_thick, cv2.LINE_AA)

    # 6. Upgraded Tactical 2D Mini-Pitch (with optional live occupancy heatmap + ball dot)
    pitch_canvas = create_pitch()

    if show_heatmap:
        max_val = float(state.pitch_heatmap.max())
        if max_val > 0.15:
            norm = np.clip((state.pitch_heatmap / max(max_val, 1.5)) * 255.0, 0, 255).astype(np.uint8)
            heat_big = cv2.resize(norm, (1050, 680), interpolation=cv2.INTER_LINEAR)
            heat_color = cv2.applyColorMap(heat_big, cv2.COLORMAP_JET)
            mask = heat_big > 22
            pitch_canvas[mask] = ((pitch_canvas[mask].astype(np.uint16) + heat_color[mask].astype(np.uint16)) >> 1).astype(np.uint8)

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
        cv2.circle(pitch_canvas, (bx, by), 7, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(pitch_canvas, (bx, by), 7, (0, 0, 0), 2, lineType=cv2.LINE_AA)

    # Add sleek header bar to Mini-Pitch
    header_h = 36
    header = np.full((header_h, 1050, 3), (22, 26, 32), dtype=np.uint8)
    ball_txt = "ON PITCH" if pitch_ball is not None else "TRACKING"
    hm_txt = "ON" if show_heatmap else "OFF"
    cv2.putText(
        header,
        f"TACTICAL MINI-PITCH   |   Team A: {team_a_count}   Team B: {team_b_count}   |   Ball: {ball_txt}   |   Heatmap [H]: {hm_txt}",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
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
