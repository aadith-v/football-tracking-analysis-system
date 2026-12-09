"""
Football Analytics System (Milestone 1 — Accuracy First, Normal-Speed Replay Default)

Execution Modes:
- Default (Option B — Full-Accuracy Analysis + Instant Normal-Speed Replay):
  Processes every frame through full-accuracy AI (player + ball + adaptive pitch),
  saves normal-FPS video & structured JSON telemetry, then plays back at exact original FPS.
- Optional (--live-preview — Option A):
  Locks display playback to exact original video FPS while AI runs asynchronously on
  the latest frame and interpolates intermediate positions (explicitly labeled as interpolated).
"""

import argparse
import json
from pathlib import Path
import threading
import time
import cv2
import torch
from ultralytics import YOLO

from analytics import CameraMotionTracker, FootballAnalyticsState
from perf_monitor import PerformanceMonitor
from video_io import VideoExporter, VideoFrameReader
from visualizer import draw_frame_analytics, resize_for_display


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Powered Football Analytics Pipeline (Milestone 1)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default="videos/messi.mp4",
        help="Path to input football video",
    )
    parser.add_argument(
        "--player-model",
        type=str,
        default="models/player_detection_best.pt",
        help="Path to player detection YOLO model",
    )
    parser.add_argument(
        "--ball-model",
        type=str,
        default="models/football-ball-detection.pt",
        help="Path to ball detection YOLO model",
    )
    parser.add_argument(
        "--pitch-model",
        type=str,
        default="models/football-pitch-detection.pt",
        help="Path to pitch keypoint YOLO model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output video path (defaults to outputs/<video>_analytics.mp4)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving annotated normal-FPS output video",
    )
    parser.add_argument(
        "--no-telemetry",
        action="store_true",
        help="Disable saving structured JSON telemetry file",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Do not auto-launch normal-speed playback after full-accuracy analysis",
    )
    parser.add_argument(
        "--replay-only",
        type=str,
        default=None,
        help="Replay an existing exported video at exact original FPS without running AI",
    )
    parser.add_argument(
        "--live-preview",
        action="store_true",
        help="Option A: play live at exact original video FPS with async AI & interpolated intermediate frames",
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help="Override exported video FPS (defaults to original source video FPS)",
    )
    parser.add_argument(
        "--export-width",
        type=int,
        default=None,
        help="Optional export width (defaults to original source resolution)",
    )
    parser.add_argument(
        "--export-height",
        type=int,
        default=None,
        help="Optional export height (defaults to original source resolution)",
    )
    parser.add_argument(
        "--player-imgsz",
        type=int,
        default=640,
        help="Inference image size for player detection/tracking (default: 640)",
    )
    parser.add_argument(
        "--ball-imgsz",
        type=int,
        default=832,
        help="Inference image size for small-ball detection (default: 832)",
    )
    parser.add_argument(
        "--pitch-imgsz",
        type=int,
        default=640,
        help="Inference image size for pitch keypoint detection (default: 640)",
    )
    parser.add_argument(
        "--pitch-interval",
        type=int,
        default=4,
        help="Max frames between pitch detections when camera is steady (default: 4; 1=every frame)",
    )
    parser.add_argument(
        "--motion-thresh",
        type=float,
        default=11.0,
        help="Camera motion threshold (thumbnail MAD) to force immediate pitch re-calibration",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="src/tracking/bytetrack_football.yaml",
        help="Ultralytics tracker config (default: src/tracking/bytetrack_football.yaml)",
    )
    parser.add_argument(
        "--target-id",
        type=int,
        default=25,
        help="Target player track ID for movement trail visualization",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Force FP32 inference instead of FP16 on CUDA",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=1280,
        help="Max width for OpenCV display window (0 disables display resizing)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV GUI windows (headless batch processing/benchmarking)",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=5,
        help="Number of initial frames excluded from performance averages",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional limit on number of frames to process (0 = full video)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable periodic debug logging",
    )
    return parser.parse_args()


def load_models(args: argparse.Namespace, device: str):
    """Load, move to target device, and fuse Conv+BN layers for all three YOLO models."""
    player_model = YOLO(args.player_model).to(device)
    ball_model = YOLO(args.ball_model).to(device)
    pitch_model = YOLO(args.pitch_model).to(device)

    player_model.fuse()
    ball_model.fuse()
    pitch_model.fuse()
    return player_model, ball_model, pitch_model


def play_exported_video(video_path: str, display_width: int):
    """Play an exported video smoothly at its exact original FPS ([R] replay, [P] pause, [ESC] quit)."""
    win_name = "Football Analytics - Normal Speed Playback"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    while True:
        cap = cv2.VideoCapture(video_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_interval = 1.0 / fps
        next_frame_time = time.perf_counter()
        quit_requested = False
        paused = False

        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                disp = resize_for_display(frame, display_width)
                cv2.putText(
                    disp,
                    f"NORMAL SPEED REPLAY ({fps:.1f} FPS) | [P] Pause  [R] Replay  [ESC] Quit",
                    (18, disp.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 245, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, disp)

            now = time.perf_counter()
            delay_ms = 0 if paused else max(1, int((next_frame_time + frame_interval - now) * 1000))
            if not paused:
                next_frame_time += frame_interval
            key = cv2.waitKey(delay_ms) & 0xFF
            if key == 27:
                quit_requested = True
                break
            elif key in (ord("p"), ord("P"), 32):
                paused = not paused
                if not paused:
                    next_frame_time = time.perf_counter()
            elif key in (ord("r"), ord("R")):
                break

        cap.release()
        if quit_requested:
            break
        if key in (ord("r"), ord("R")):
            continue

        # At end of clip, wait for [R] to replay or any other key/ESC to exit
        end_key = cv2.waitKey(0) & 0xFF
        if end_key not in (ord("r"), ord("R")):
            break

    cv2.destroyWindow(win_name)


def save_telemetry_json(
    telemetry_path: Path,
    args: argparse.Namespace,
    reader: VideoFrameReader,
    perf: PerformanceMonitor,
    state: FootballAnalyticsState,
):
    """Persist structured frame-by-frame telemetry for Phase 2/3 analytics."""
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    summary = perf.get_summary()
    payload = {
        "metadata": {
            "video": args.video,
            "width": reader.width,
            "height": reader.height,
            "source_fps": reader.fps,
            "total_frames": state.total_frames,
            "processing_fps": round(summary["average_fps"], 3),
            "ball_detected_frames": state.ball_detected_frames,
            "unique_player_ids": len(state.player_positions),
            "mode": "full_accuracy",
        },
        "frames": state.telemetry_frames,
    }
    with open(telemetry_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    print(f"Saved telemetry: {telemetry_path} ({len(state.telemetry_frames)} frames)")


def run_live_preview_mode(
    args: argparse.Namespace,
    player_model,
    ball_model,
    pitch_model,
    reader: VideoFrameReader,
    use_fp16: bool,
    cuda_available: bool,
):
    """Option A: 1x source-FPS playback with async background AI & explicit interpolation notice."""
    state = FootballAnalyticsState(
        fps=reader.fps,
        frame_width=reader.width,
        target_id=args.target_id,
        record_telemetry=False,
    )
    motion_tracker = CameraMotionTracker(stride=16, motion_thresh=args.motion_thresh)
    perf = PerformanceMonitor(
        source_fps=reader.fps,
        player_imgsz=args.player_imgsz,
        ball_imgsz=args.ball_imgsz,
        pitch_imgsz=args.pitch_imgsz,
        use_fp16=use_fp16,
        tracker_name=args.tracker,
        update_interval=10,
    )

    lock = threading.Lock()
    latest_frame_holder = {"frame": None, "idx": 0, "stop": False}
    latest_ai = {
        "players": [],
        "pitch_players": [],
        "pitch_ball": None,
        "ball_draw": None,
        "ai_fps": 0.0,
        "dx_accum": 0.0,
        "dy_accum": 0.0,
    }

    def ai_worker():
        frames_since_pitch = args.pitch_interval
        last_seen_idx = 0
        ai_times = []
        with torch.inference_mode():
            while not latest_frame_holder["stop"]:
                with lock:
                    f = latest_frame_holder["frame"]
                    idx = latest_frame_holder["idx"]
                if f is None or idx == last_seen_idx:
                    time.sleep(0.002)
                    continue
                last_seen_idx = idx
                t0 = time.perf_counter()

                p_res = player_model.track(
                    f,
                    persist=True,
                    classes=[2],
                    imgsz=args.player_imgsz,
                    half=use_fp16,
                    tracker=args.tracker,
                    verbose=False,
                )
                b_res = ball_model.predict(
                    f, imgsz=args.ball_imgsz, conf=0.2, half=use_fp16, verbose=False
                )
                need_pitch = (
                    args.pitch_interval <= 1
                    or state.homography_matrix is None
                    or frames_since_pitch >= args.pitch_interval
                    or motion_tracker.last_mad >= args.motion_thresh
                )
                if need_pitch:
                    k_res = pitch_model.predict(
                        f, imgsz=args.pitch_imgsz, half=use_fp16, verbose=False
                    )
                    state.update_pitch(k_res[0], camera_mad=motion_tracker.last_mad)
                    motion_tracker.update_pitch_reference(f)
                    frames_since_pitch = 0
                else:
                    frames_since_pitch += 1
                    state.mark_pitch_cached()

                if cuda_available:
                    torch.cuda.synchronize()

                with lock:
                    b_draw = state.process_ball(b_res[0], frame_height=reader.height)
                    p_data, p_players, p_ball = state.process_players(
                        f, p_res[0], player_model.names, idx
                    )
                    dt = time.perf_counter() - t0
                    ai_times.append(dt)
                    if len(ai_times) > 15:
                        ai_times.pop(0)
                    avg_dt = sum(ai_times) / len(ai_times)
                    latest_ai["players"] = p_data
                    latest_ai["pitch_players"] = p_players
                    latest_ai["pitch_ball"] = p_ball
                    latest_ai["ball_draw"] = b_draw
                    latest_ai["ai_fps"] = 1.0 / avg_dt if avg_dt > 0 else 0.0
                    latest_ai["dx_accum"] = 0.0
                    latest_ai["dy_accum"] = 0.0

    worker = threading.Thread(target=ai_worker, daemon=True)
    worker.start()

    if not args.no_display:
        cv2.namedWindow("Football Analytics", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Football Analytics", 1280, 720)
        cv2.namedWindow("Mini Pitch", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Mini Pitch", 700, 477)

    frame_index = 0
    frame_interval = 1.0 / reader.fps if reader.fps > 0 else 1.0 / 30.0
    next_deadline = time.perf_counter()
    show_heatmap = True
    show_kp_labels = False
    paused = False
    t_wall_start = time.perf_counter()

    try:
        while True:
            if args.max_frames > 0 and frame_index >= args.max_frames:
                break
            ok, frame = reader.read()
            if not ok:
                break
            frame_index += 1

            dx_cam, dy_cam, _ = motion_tracker.step(frame)
            with lock:
                latest_frame_holder["frame"] = frame.copy()
                latest_frame_holder["idx"] = frame_index
                state.apply_camera_compensation(dx_cam, dy_cam)
                latest_ai["dx_accum"] += dx_cam
                latest_ai["dy_accum"] += dy_cam
                sx = latest_ai["dx_accum"]
                sy = latest_ai["dy_accum"]

                # Camera-pan shift cached boxes between AI keyframes for smooth 1x visual preview
                shifted_players = []
                for p in latest_ai["players"]:
                    x1, y1, x2, y2 = p["bbox"]
                    cx, cy = p["center"]
                    fx, fy = p["foot"]
                    shifted_players.append(
                        {
                            **p,
                            "bbox": (int(x1 + sx), int(y1 + sy), int(x2 + sx), int(y2 + sy)),
                            "center": (int(cx + sx), int(cy + sy)),
                            "foot": (int(fx + sx), int(fy + sy)),
                        }
                    )
                b_draw = latest_ai["ball_draw"]
                shifted_ball = (
                    (int(b_draw[0] + sx), int(b_draw[1] + sy), int(b_draw[2] + sx), int(b_draw[3] + sy), b_draw[4])
                    if b_draw is not None
                    else None
                )
                p_players = latest_ai["pitch_players"]
                p_ball = latest_ai["pitch_ball"]
                ai_fps = latest_ai["ai_fps"]

            mode_txt = f"LIVE PREVIEW (PLAYBACK {reader.fps:.0f} FPS | AI {ai_fps:.1f} FPS - INTERPOLATED)"
            pitch_img = draw_frame_analytics(
                frame=frame,
                state=state,
                players_data=shifted_players,
                pitch_players=p_players,
                pitch_ball=p_ball,
                ball_draw_info=shifted_ball,
                perf_monitor=perf,
                show_heatmap=show_heatmap,
                show_kp_labels=show_kp_labels,
                mode_label=mode_txt,
            )

            if not args.no_display:
                cv2.imshow("Football Analytics", resize_for_display(frame, args.display_width))
                cv2.imshow("Mini Pitch", pitch_img)

            now = time.perf_counter()
            delay_ms = 0 if paused else max(1, int((next_deadline + frame_interval - now) * 1000))
            if not paused:
                next_deadline += frame_interval
            if not args.no_display:
                key = cv2.waitKey(delay_ms) & 0xFF
                if key == 27:
                    break
                elif key in (ord("h"), ord("H")):
                    show_heatmap = not show_heatmap
                elif key in (ord("k"), ord("K")):
                    show_kp_labels = not show_kp_labels
                elif key in (ord("p"), ord("P")):
                    paused = not paused
                    if not paused:
                        next_deadline = time.perf_counter()
            else:
                sleep_s = (next_deadline - time.perf_counter())
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        latest_frame_holder["stop"] = True
        worker.join(timeout=1.0)
        if not args.no_display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_wall_start
    print(
        f"\nLive Preview finished: {frame_index} frames in {elapsed:.2f}s "
        f"({frame_index / max(elapsed, 1e-6):.2f} playback FPS | AI worker ~{latest_ai['ai_fps']:.2f} FPS)"
    )


def main():
    args = parse_args()

    if args.replay_only is not None:
        play_exported_video(args.replay_only, args.display_width)
        return

    cuda_available = torch.cuda.is_available()
    device = "cuda" if cuda_available else "cpu"
    use_fp16 = cuda_available and (not args.fp32)

    print(
        f"Initializing Football Analytics | Device: {device.upper()}"
        + (f" ({torch.cuda.get_device_name(0)})" if cuda_available else "")
        + f" | Precision: {'FP16' if use_fp16 else 'FP32'}"
        + (" | Mode: LIVE PREVIEW (Option A)" if args.live_preview else " | Mode: FULL-ACCURACY ANALYSIS (Option B)")
    )

    player_model, ball_model, pitch_model = load_models(args, device)

    reader = VideoFrameReader(args.video, queue_size=8).start()
    print(
        f"Input Video: {args.video} | {reader.width}x{reader.height} @ {reader.fps:.2f} FPS "
        f"| {reader.frame_count} frames"
    )

    if args.live_preview:
        try:
            run_live_preview_mode(
                args, player_model, ball_model, pitch_model, reader, use_fp16, cuda_available
            )
        finally:
            reader.release()
        return

    # Option B (Default): Full-accuracy frame-by-frame analysis + export + telemetry + instant replay
    stem = Path(args.video).stem
    output_path = None
    if not args.no_save:
        output_path = args.output or str(Path("outputs") / f"{stem}_analytics.mp4")

    exporter = None
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        export_fps = args.output_fps if args.output_fps else reader.fps
        export_size = (
            (args.export_width, args.export_height)
            if (args.export_width and args.export_height)
            else None
        )
        exporter = VideoExporter(
            output_path=output_path,
            fps=export_fps,
            frame_size=(reader.width, reader.height),
            export_size=export_size,
        )
        print(
            f"Exporting Video: {output_path} | {exporter.target_size[0]}x{exporter.target_size[1]} "
            f"@ {exporter.fps:.2f} FPS (audio not preserved by OpenCV VideoWriter)"
        )

    if not args.no_display:
        cv2.namedWindow("Football Analytics", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Football Analytics", 1280, 720)
        cv2.namedWindow("Mini Pitch", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Mini Pitch", 700, 477)

    state = FootballAnalyticsState(
        fps=reader.fps,
        frame_width=reader.width,
        target_id=args.target_id,
        record_telemetry=not args.no_telemetry,
    )
    motion_tracker = CameraMotionTracker(stride=16, motion_thresh=args.motion_thresh)
    perf = PerformanceMonitor(
        source_fps=reader.fps,
        player_imgsz=args.player_imgsz,
        ball_imgsz=args.ball_imgsz,
        pitch_imgsz=args.pitch_imgsz,
        use_fp16=use_fp16,
        tracker_name=args.tracker,
        update_interval=10,
    )

    frame_index = 0
    frames_since_pitch = args.pitch_interval
    show_heatmap = True
    show_kp_labels = False
    paused = False
    user_aborted = False

    try:
        with torch.inference_mode():
            while True:
                if args.max_frames > 0 and frame_index >= args.max_frames:
                    break

                t_frame_start = time.perf_counter()

                t_r0 = time.perf_counter()
                success, frame = reader.read()
                t_r1 = time.perf_counter()
                if not success:
                    break

                frame_index += 1
                is_warmup = frame_index <= args.warmup_frames

                # Fast camera pan compensation (<1 ms on 4K)
                dx_cam, dy_cam, pitch_moved = motion_tracker.step(frame)
                state.apply_camera_compensation(dx_cam, dy_cam)

                # 1. Player detection & tracking (class 2 = player only)
                t_p0 = time.perf_counter()
                player_results = player_model.track(
                    frame,
                    persist=True,
                    classes=[2],
                    imgsz=args.player_imgsz,
                    half=use_fp16,
                    tracker=args.tracker,
                    verbose=False,
                )
                t_p1 = time.perf_counter()

                # 2. Dedicated ball detection
                t_b0 = time.perf_counter()
                ball_results = ball_model.predict(
                    frame,
                    imgsz=args.ball_imgsz,
                    conf=0.2,
                    half=use_fp16,
                    verbose=False,
                )
                t_b1 = time.perf_counter()

                # 3. Adaptive pitch keypoint detection + RANSAC/RMSE homography update
                t_k0 = time.perf_counter()
                need_pitch = (
                    args.pitch_interval <= 1
                    or state.homography_matrix is None
                    or frames_since_pitch >= args.pitch_interval
                    or pitch_moved
                )
                if need_pitch:
                    pitch_results = pitch_model.predict(
                        frame,
                        imgsz=args.pitch_imgsz,
                        half=use_fp16,
                        verbose=False,
                    )
                    state.update_pitch(pitch_results[0], camera_mad=motion_tracker.last_mad)
                    motion_tracker.update_pitch_reference(frame)
                    frames_since_pitch = 0
                else:
                    frames_since_pitch += 1
                    state.mark_pitch_cached()

                if cuda_available:
                    torch.cuda.synchronize()
                t_k1 = time.perf_counter()

                # 4. Analytics (Kalman ball + stitched player IDs + Kalman pitch coords)
                t_a0 = time.perf_counter()
                ball_draw_info = state.process_ball(
                    ball_results[0], frame_height=reader.height
                )
                players_data, pitch_players, pitch_ball = state.process_players(
                    frame, player_results[0], player_model.names, frame_index
                )
                t_a1 = time.perf_counter()

                # 5. Visualization
                t_d0 = time.perf_counter()
                pitch_img = draw_frame_analytics(
                    frame=frame,
                    state=state,
                    players_data=players_data,
                    pitch_players=pitch_players,
                    pitch_ball=pitch_ball,
                    ball_draw_info=ball_draw_info,
                    perf_monitor=perf,
                    show_heatmap=show_heatmap,
                    show_kp_labels=show_kp_labels,
                )
                t_d1 = time.perf_counter()

                # 6. Display and/or Export
                t_w0 = time.perf_counter()
                if not args.no_display:
                    cv2.imshow("Football Analytics", resize_for_display(frame, args.display_width))
                    cv2.imshow("Mini Pitch", pitch_img)

                    while True:
                        key = cv2.waitKey(0 if paused else 1) & 0xFF
                        if key == 27:
                            user_aborted = True
                            break
                        elif key in (ord("h"), ord("H")):
                            show_heatmap = not show_heatmap
                        elif key in (ord("k"), ord("K")):
                            show_kp_labels = not show_kp_labels
                        elif key in (ord("p"), ord("P")):
                            paused = not paused
                            if not paused:
                                break
                        if not paused:
                            break

                if exporter is not None:
                    exporter.write(frame)
                t_w1 = time.perf_counter()

                t_frame_end = time.perf_counter()

                perf.record_frame(
                    read_ms=(t_r1 - t_r0) * 1000.0,
                    player_ms=(t_p1 - t_p0) * 1000.0,
                    ball_ms=(t_b1 - t_b0) * 1000.0,
                    pitch_ms=(t_k1 - t_k0) * 1000.0 if need_pitch else 0.0,
                    pitch_ran=need_pitch,
                    analytics_ms=(t_a1 - t_a0) * 1000.0,
                    draw_ms=(t_d1 - t_d0) * 1000.0,
                    write_display_ms=(t_w1 - t_w0) * 1000.0,
                    total_ms=(t_frame_end - t_frame_start) * 1000.0,
                    is_warmup=is_warmup,
                )

                if args.debug and frame_index % 30 == 0:
                    print(
                        f"[Frame {frame_index}] Proc FPS: {perf.current_fps:.2f} | "
                        f"Players: {len(players_data)} | Ball det: {state.ball_detected_frames}/{state.total_frames}"
                    )

                if user_aborted:
                    break
    finally:
        reader.release()
        if exporter is not None:
            exporter.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print()
    print(perf.format_report())
    if state.total_frames > 0:
        det_rate = round(state.ball_detected_frames / state.total_frames * 100.0, 2)
        print(
            f"Ball detection rate (Kalman-gated): {det_rate}% "
            f"({state.ball_detected_frames}/{state.total_frames})"
        )
        print(
            f"Unique tracked player IDs: {len(state.player_positions)} "
            f"(stitched {len(state._id_remap)} track fragments)"
        )
        print(
            f"Last homography quality: {state.homography_status} "
            f"(inliers={state.last_homography_inliers}, rmse={state.last_homography_rmse:.2f}m)"
        )

    if not args.no_telemetry and state.telemetry_frames:
        telemetry_path = Path("outputs") / f"{stem}_telemetry.json"
        save_telemetry_json(telemetry_path, args, reader, perf, state)

    if (
        not user_aborted
        and output_path is not None
        and not args.no_display
        and not args.no_play
    ):
        print(f"Launching normal-speed replay ({reader.fps:.2f} FPS): {output_path}")
        play_exported_video(output_path, args.display_width)


if __name__ == "__main__":
    main()
