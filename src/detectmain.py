"""
Football Analytics System (CMC 2.0 — Accuracy First, Normal-Speed Replay Default)

Execution Modes:
- Default (Option B — Full-Accuracy Analysis + Instant Normal-Speed Replay):
  Processes every frame through full-accuracy AI (player + ball + adaptive pitch),
  estimates robust 2D camera motion (masked LK + RANSAC Affine2D + pitch-homography derivation),
  saves normal-FPS video & structured JSON telemetry, then plays back at exact original FPS.
- Optional (--live-preview — Option A):
  Plays video live with async background AI & 3x3 camera-motion-warped intermediate overlays.
"""

import argparse
import csv
import json
from pathlib import Path
import threading
import time
import cv2
import torch
from ultralytics import YOLO

from analytics import FootballAnalyticsState, extract_dynamic_boxes
from camera_motion import CameraMotionEstimator, warp_point_3x3
from perf_monitor import PerformanceMonitor
from tactical_engine import TacticalIntelligenceEngine
from video_io import VideoExporter, VideoFrameReader
from visualizer import draw_frame_analytics, resize_for_display


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Powered Football Analytics Pipeline (Camera Motion Compensation 2.0)"
    )
    parser.add_argument("--video", type=str, default="videos/messi.mp4", help="Path to input football video")
    parser.add_argument("--player-model", type=str, default="models/player_detection_best.pt", help="Player YOLO model path")
    parser.add_argument("--ball-model", type=str, default="models/football-ball-detection.pt", help="Ball YOLO model path")
    parser.add_argument("--pitch-model", type=str, default="models/football-pitch-detection.pt", help="Pitch keypoint YOLO model path")
    parser.add_argument("--output", type=str, default=None, help="Custom output video path (defaults to outputs/<video>_analytics.mp4)")
    parser.add_argument("--no-save", action="store_true", help="Disable saving annotated normal-FPS output video")
    parser.add_argument("--no-telemetry", action="store_true", help="Disable saving structured JSON telemetry file")
    parser.add_argument("--no-play", action="store_true", help="Do not auto-launch normal-speed replay after full-accuracy analysis")
    parser.add_argument("--watch-live", action="store_true", help="Show live slow AI frames during compilation (disabled by default for faster compile & seamless 1x replay)")
    parser.add_argument("--use-cache", action="store_true", help="If exported outputs already exist, skip AI compilation and play immediately")
    parser.add_argument("--replay-only", type=str, default=None, help="Replay an existing exported video at exact original FPS")
    parser.add_argument("--live-preview", action="store_true", help="Option A: live preview with async AI & interpolated intermediate frames")
    parser.add_argument("--output-fps", type=float, default=None, help="Override exported video FPS (defaults to original source FPS)")
    parser.add_argument("--export-width", type=int, default=None, help="Optional export width (defaults to original resolution)")
    parser.add_argument("--export-height", type=int, default=None, help="Optional export height (defaults to original resolution)")
    parser.add_argument("--player-imgsz", type=int, default=640, help="Player detection inference size (default: 640)")
    parser.add_argument("--ball-imgsz", type=int, default=832, help="Ball detection inference size (default: 832)")
    parser.add_argument("--pitch-imgsz", type=int, default=640, help="Pitch keypoint inference size (default: 640)")
    parser.add_argument("--pitch-interval", type=int, default=4, help="Max frames between pitch detections when steady (default: 4)")
    parser.add_argument("--motion-thresh", type=float, default=11.0, help="Thumbnail MAD threshold to trigger pitch re-calibration")
    parser.add_argument("--cmc-width", type=int, default=640, help="Working width for masked Lucas-Kanade camera motion estimator")
    parser.add_argument("--tracker", type=str, default="src/tracking/bytetrack_football.yaml", help="Ultralytics tracker config")
    parser.add_argument("--target-id", type=int, default=25, help="Target player track ID for movement trail")
    parser.add_argument("--fp32", action="store_true", help="Force FP32 inference instead of FP16 on CUDA")
    parser.add_argument("--display-width", type=int, default=1280, help="Max width for OpenCV display window (0 disables display resizing)")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI windows")
    parser.add_argument("--dashboard", action="store_true", help="Launch Coach Analytics Dashboard after processing")
    parser.add_argument("--warmup-frames", type=int, default=5, help="Initial frames excluded from performance averages")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit on number of frames to process (0 = full video)")
    parser.add_argument("--debug", action="store_true", help="Enable periodic debug logging")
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


def play_exported_video(video_path: str, display_width: int, minipitch_path: str | None = None):
    """Play exported main video (and Mini Pitch if available) in lockstep at exact original FPS."""
    win_main = "Football Analytics"
    cv2.namedWindow(win_main, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_main, 1280, 720)

    has_pitch = minipitch_path is not None and Path(minipitch_path).exists()
    win_pitch = "Mini Pitch"
    if has_pitch:
        cv2.namedWindow(win_pitch, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_pitch, 700, 477)

    while True:
        cap = cv2.VideoCapture(video_path)
        cap_pitch = cv2.VideoCapture(minipitch_path) if has_pitch else None
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_interval = 1.0 / fps
        next_frame_time = time.perf_counter()
        quit_requested = False
        paused = False
        key = 255

        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                disp = resize_for_display(frame, display_width)
                cv2.putText(
                    disp,
                    f"1x REPLAY ({fps:.1f} FPS) | [P] Pause  [R] Replay  [ESC] Quit",
                    (18, disp.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 245, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_main, disp)

                if cap_pitch is not None:
                    ok_p, p_frame = cap_pitch.read()
                    if ok_p:
                        cv2.imshow(win_pitch, p_frame)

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
        if cap_pitch is not None:
            cap_pitch.release()
        if quit_requested:
            break
        if key in (ord("r"), ord("R")):
            continue

        end_key = cv2.waitKey(0) & 0xFF
        if end_key not in (ord("r"), ord("R")):
            break

    cv2.destroyAllWindows()


def save_telemetry_json(
    telemetry_path: Path,
    args: argparse.Namespace,
    reader: VideoFrameReader,
    perf: PerformanceMonitor,
    state: FootballAnalyticsState,
    tactical_engine: TacticalIntelligenceEngine | None = None,
):
    """Persist structured frame-by-frame telemetry, Milestone 2 stats, and Milestone 3 tactical reports."""
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    summary = perf.get_summary()
    player_summary = state.build_player_summary()
    stem = Path(args.video).stem

    tactical_bundle = None
    if tactical_engine is not None:
        tactical_bundle = tactical_engine.finalize_summary(
            state.telemetry_frames,
            state.player_roles,
            state.player_teams,
            state.attack_dir_estimator.team_a_dir,
            state.attack_dir_estimator.team_b_dir,
        )
        if len(tactical_engine.frame_records) == len(state.telemetry_frames):
            for t_fr, m3_fr in zip(state.telemetry_frames, tactical_engine.frame_records):
                t_fr["tactical"] = m3_fr

        tactical_engine.export_milestone3_files(Path("outputs") / "milestone3", stem, tactical_bundle)

    payload = {
        "metadata": {
            "video": args.video,
            "width": reader.width,
            "height": reader.height,
            "source_fps": reader.fps,
            "total_frames": state.total_frames,
            "processing_fps": round(summary["average_fps"], 3),
            "cmc_avg_ms": round(summary["avg_cmc_ms"], 3),
            "cmc_avg_inliers": round(summary["avg_cmc_inliers"], 1),
            "cmc_reliable_pct": round(summary["cmc_reliable_pct"], 2),
            "homography_valid_pct": round(summary["homography_valid_pct"], 2),
            "ball_detected_frames": state.ball_detected_frames,
            "unique_player_ids": len(state.player_positions),
            "attack_dir_team_a": state.attack_dir_estimator.team_a_dir,
            "attack_dir_team_b": state.attack_dir_estimator.team_b_dir,
            "attack_dir_evidence": state.attack_dir_estimator.evidence,
            "mode": "full_accuracy",
        },
        "summary": {
            "player_stats": player_summary,
            "tactical": tactical_bundle,
        },
        "frames": state.telemetry_frames,
    }
    with open(telemetry_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    print(f"Saved telemetry: {telemetry_path} ({len(state.telemetry_frames)} frames)")

    if tactical_engine is not None and tactical_bundle is not None:
        report_path = tactical_engine.export_coach_match_report(
            Path("outputs") / "milestone3", stem, payload["metadata"], player_summary, tactical_bundle
        )
        print(f"Saved coach match report: {report_path}")

    csv_path = telemetry_path.with_name(f"{stem}_player_stats.csv")
    if player_summary:
        with open(csv_path, "w", newline="", encoding="utf-8") as cfp:
            writer = csv.DictWriter(cfp, fieldnames=list(player_summary[0].keys()))
            writer.writeheader()
            writer.writerows(player_summary)
        print(f"Saved player stats CSV: {csv_path} ({len(player_summary)} tracked entities)")
    return player_summary


def run_live_preview_mode(
    args: argparse.Namespace,
    player_model,
    ball_model,
    pitch_model,
    reader: VideoFrameReader,
    use_fp16: bool,
    cuda_available: bool,
):
    """Option A: 1x source-FPS playback with async background AI & 3x3 CMC-warped overlays."""
    import numpy as np

    state = FootballAnalyticsState(
        fps=reader.fps,
        frame_width=reader.width,
        target_id=args.target_id,
        record_telemetry=False,
    )
    cmc_display = CameraMotionEstimator(work_width=args.cmc_width)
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
        "ball_state": None,
        "ai_fps": 0.0,
        "M_accum": np.eye(3, dtype=np.float64),
    }

    def ai_worker():
        frames_since_pitch = args.pitch_interval
        last_seen_idx = 0
        ai_times = []
        cmc_ai = CameraMotionEstimator(work_width=args.cmc_width)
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
                    classes=[0, 1, 2, 3],
                    conf=0.15,
                    imgsz=args.player_imgsz,
                    half=use_fp16,
                    tracker=args.tracker,
                    verbose=False,
                )
                b_res = ball_model.predict(
                    f, imgsz=args.ball_imgsz, conf=0.08, half=use_fp16, verbose=False
                )
                dyn_boxes = extract_dynamic_boxes(p_res[0], b_res[0])

                need_pitch = (
                    args.pitch_interval <= 1
                    or state.homography_matrix is None
                    or frames_since_pitch >= args.pitch_interval
                    or cmc_ai.last_mad >= args.motion_thresh
                )
                H_new, valid_h = None, False
                if need_pitch:
                    k_res = pitch_model.predict(
                        f, imgsz=args.pitch_imgsz, half=use_fp16, verbose=False
                    )
                    H_new, valid_h = state.evaluate_pitch_homography(k_res[0])
                    cmc_ai.update_pitch_reference(f)
                    frames_since_pitch = 0
                else:
                    frames_since_pitch += 1

                if cuda_available:
                    torch.cuda.synchronize()

                cmc_res = cmc_ai.estimate(
                    f,
                    dynamic_boxes=dyn_boxes,
                    H_prev=state.homography_matrix,
                    H_curr=H_new,
                    homography_fresh=valid_h,
                )
                with lock:
                    state.commit_homography(H_new, valid_h, cmc_res)
                    state.apply_camera_motion(cmc_res)
                    b_state = state.process_ball(
                        b_res[0],
                        player_result=p_res[0],
                        player_names=player_model.names,
                        frame_height=reader.height,
                    )
                    p_data, p_players, p_ball = state.process_players(
                        f, p_res[0], player_model.names, idx, ball_state=b_state
                    )
                    dt = time.perf_counter() - t0
                    ai_times.append(dt)
                    if len(ai_times) > 15:
                        ai_times.pop(0)
                    avg_dt = sum(ai_times) / len(ai_times)
                    latest_ai["players"] = p_data
                    latest_ai["pitch_players"] = p_players
                    latest_ai["pitch_ball"] = p_ball
                    latest_ai["ball_state"] = b_state
                    latest_ai["ai_fps"] = 1.0 / avg_dt if avg_dt > 0 else 0.0
                    latest_ai["M_accum"] = np.eye(3, dtype=np.float64)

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

            cmc_step = cmc_display.estimate(frame)
            with lock:
                latest_frame_holder["frame"] = frame.copy()
                latest_frame_holder["idx"] = frame_index
                if cmc_step.is_camera_cut:
                    latest_ai["M_accum"] = np.eye(3, dtype=np.float64)
                    latest_ai["players"] = []
                    latest_ai["ball_state"] = None
                elif cmc_step.reliable:
                    latest_ai["M_accum"] = cmc_step.transform_3x3 @ latest_ai["M_accum"]
                M = latest_ai["M_accum"]

                warped_players = []
                for p in latest_ai["players"]:
                    x1, y1, x2, y2 = p["bbox"]
                    nx1, ny1 = warp_point_3x3(M, (x1, y1))
                    nx2, ny2 = warp_point_3x3(M, (x2, y2))
                    ncx, ncy = warp_point_3x3(M, p["center"])
                    nfx, nfy = warp_point_3x3(M, p["foot"])
                    warped_players.append(
                        {
                            **p,
                            "bbox": (int(nx1), int(ny1), int(nx2), int(ny2)),
                            "center": (int(ncx), int(ncy)),
                            "foot": (int(nfx), int(nfy)),
                        }
                    )
                b_state = latest_ai["ball_state"]
                p_players = latest_ai["pitch_players"]
                p_ball = latest_ai["pitch_ball"]
                ai_fps = latest_ai["ai_fps"]

            mode_txt = f"LIVE PREVIEW (PLAYBACK {reader.fps:.0f} FPS | AI {ai_fps:.1f} FPS - INTERPOLATED)"
            pitch_img = draw_frame_analytics(
                frame=frame,
                state=state,
                players_data=warped_players,
                pitch_players=p_players,
                pitch_ball=p_ball,
                ball_state=b_state,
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
                sleep_s = next_deadline - time.perf_counter()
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
        mp_guess = str(Path(args.replay_only).with_name(Path(args.replay_only).stem.replace("_analytics", "") + "_minipitch.mp4"))
        play_exported_video(args.replay_only, args.display_width, minipitch_path=mp_guess)
        return

    stem = Path(args.video).stem
    cached_main = args.output or str(Path("outputs") / f"{stem}_analytics.mp4")
    cached_pitch = str(Path(cached_main).with_name(f"{stem}_minipitch.mp4"))
    if args.use_cache and Path(cached_main).exists() and not args.no_display:
        print(f"Using cached outputs for instant normal-speed replay: {cached_main}")
        play_exported_video(cached_main, args.display_width, minipitch_path=cached_pitch)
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

    # Option B (Default): Full-accuracy frame-by-frame analysis + CMC 2.0 + export + telemetry + replay
    stem = Path(args.video).stem
    output_path = None
    if not args.no_save:
        output_path = args.output or str(Path("outputs") / f"{stem}_analytics.mp4")

    exporter = None
    pitch_exporter = None
    if output_path is not None:
        if Path(output_path).exists():
            print(f"[Notice] Overwriting existing export at {output_path}")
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
        pitch_out_path = str(Path(output_path).with_name(f"{stem}_minipitch.mp4"))
        pitch_exporter = VideoExporter(
            output_path=pitch_out_path,
            fps=export_fps,
            frame_size=(1050, 716),
        )
        print(
            f"Exporting Video: {output_path} + {pitch_out_path} | "
            f"{exporter.target_size[0]}x{exporter.target_size[1]} @ {exporter.fps:.2f} FPS (audio not preserved by OpenCV VideoWriter)"
        )

    show_during_compile = args.watch_live and (not args.no_display)
    if show_during_compile:
        cv2.namedWindow("Football Analytics", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Football Analytics", 1280, 720)
        cv2.namedWindow("Mini Pitch", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Mini Pitch", 700, 477)
    elif not args.no_display:
        print("Compiling full-accuracy video + Mini Pitch silently for smooth 1x replay (pass --watch-live to preview while compiling)...")

    state = FootballAnalyticsState(
        fps=reader.fps,
        frame_width=reader.width,
        target_id=args.target_id,
        record_telemetry=not args.no_telemetry,
    )
    tactical_engine = TacticalIntelligenceEngine(fps=reader.fps)
    camera_estimator = CameraMotionEstimator(work_width=args.cmc_width)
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
    heatmap_modes = ["all", "team_a", "team_b", "off"]
    heatmap_idx = 0
    show_kp_labels = False
    show_team_shape = True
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

                # 1. Player + Goalkeeper + Referee tracking (also keeps ball cls=0 at conf>=0.15)
                t_p0 = time.perf_counter()
                player_results = player_model.track(
                    frame,
                    persist=True,
                    classes=[0, 1, 2, 3],
                    conf=0.15,
                    imgsz=args.player_imgsz,
                    half=use_fp16,
                    tracker=args.tracker,
                    verbose=False,
                )
                t_p1 = time.perf_counter()

                # 2. Dedicated ball detection (low conf=0.08 allowed strictly inside Kalman gate)
                t_b0 = time.perf_counter()
                ball_results = ball_model.predict(
                    frame,
                    imgsz=args.ball_imgsz,
                    conf=0.08,
                    half=use_fp16,
                    verbose=False,
                )
                t_b1 = time.perf_counter()

                # 3. Adaptive pitch keypoint detection + strict landmark homography evaluation (skip on close-up)
                t_k0 = time.perf_counter()
                closeup_pre = state.is_closeup_boxes(player_results[0], reader.height)
                if closeup_pre and state.last_scene is not None:
                    state.last_scene.projection_allowed = False
                need_pitch = (not closeup_pre) and (
                    args.pitch_interval <= 1
                    or state.homography_matrix is None
                    or frames_since_pitch >= args.pitch_interval
                    or camera_estimator.last_mad >= args.motion_thresh
                )
                H_new, valid_h = None, False
                if need_pitch:
                    pitch_results = pitch_model.predict(
                        frame,
                        imgsz=args.pitch_imgsz,
                        half=use_fp16,
                        verbose=False,
                    )
                    H_new, valid_h = state.evaluate_pitch_homography(
                        pitch_results[0], frame_w=reader.width, frame_h=reader.height
                    )
                    camera_estimator.update_pitch_reference(frame)
                    frames_since_pitch = 0
                else:
                    frames_since_pitch += 1

                if cuda_available and need_pitch:
                    torch.cuda.synchronize()
                t_k1 = time.perf_counter()

                # 4. Camera Motion Compensation 2.0 (dynamic-masked LK+RANSAC + pitch-homography derivation)
                t_c0 = time.perf_counter()
                dynamic_boxes = extract_dynamic_boxes(player_results[0], ball_results[0])
                cmc_res = camera_estimator.estimate(
                    frame,
                    dynamic_boxes=dynamic_boxes,
                    H_prev=state.homography_matrix,
                    H_curr=H_new,
                    homography_fresh=valid_h,
                )
                t_c1 = time.perf_counter()

                # If camera cut detected and pitch model skipped this frame, run pitch detection immediately (unless close-up)
                if cmc_res.is_camera_cut and not need_pitch and not closeup_pre:
                    t_k_cut0 = time.perf_counter()
                    pitch_results = pitch_model.predict(
                        frame, imgsz=args.pitch_imgsz, half=use_fp16, verbose=False
                    )
                    H_new, valid_h = state.evaluate_pitch_homography(
                        pitch_results[0], frame_w=reader.width, frame_h=reader.height
                    )
                    camera_estimator.update_pitch_reference(frame)
                    frames_since_pitch = 0
                    need_pitch = True
                    t_k1 += time.perf_counter() - t_k_cut0

                # 5. Commit homography & apply 3x3 camera compensation + dual-coordinate analytics
                t_a0 = time.perf_counter()
                state.commit_homography(H_new, valid_h, cmc_res, allow_recalibration=not closeup_pre)
                state.apply_camera_motion(cmc_res)
                ball_state = state.process_ball(
                    ball_results[0],
                    player_result=player_results[0],
                    player_names=player_model.names,
                    frame_height=reader.height,
                )
                players_data, pitch_players, pitch_ball = state.process_players(
                    frame, player_results[0], player_model.names, frame_index, ball_state=ball_state
                )
                tac_out = tactical_engine.step(
                    frame_index=frame_index,
                    ball_state=ball_state,
                    players_data=players_data,
                    attack_dir_a=state.attack_dir_estimator.team_a_dir,
                    attack_dir_b=state.attack_dir_estimator.team_b_dir,
                    projection_allowed=bool(state.last_scene and state.last_scene.projection_allowed),
                )
                t_a1 = time.perf_counter()

                # 6. Visualization
                t_d0 = time.perf_counter()
                hm_mode = heatmap_modes[heatmap_idx]
                pitch_img = draw_frame_analytics(
                    frame=frame,
                    state=state,
                    players_data=players_data,
                    pitch_players=pitch_players,
                    pitch_ball=pitch_ball,
                    ball_state=ball_state,
                    perf_monitor=perf,
                    show_heatmap=(hm_mode != "off"),
                    heatmap_mode=hm_mode,
                    show_kp_labels=show_kp_labels,
                    tactical_out=tac_out,
                    show_team_shape=show_team_shape,
                )
                t_d1 = time.perf_counter()

                # 7. Export (and optional live preview window if --watch-live)
                t_w0 = time.perf_counter()
                if show_during_compile:
                    cv2.imshow("Football Analytics", resize_for_display(frame, args.display_width))
                    cv2.imshow("Mini Pitch", pitch_img)

                    while True:
                        key = cv2.waitKey(0 if paused else 1) & 0xFF
                        if key == 27:
                            user_aborted = True
                            break
                        elif key in (ord("h"), ord("H")):
                            heatmap_idx = (heatmap_idx + 1) % len(heatmap_modes)
                        elif key in (ord("k"), ord("K")):
                            show_kp_labels = not show_kp_labels
                        elif key in (ord("s"), ord("S")):
                            show_team_shape = not show_team_shape
                        elif key in (ord("p"), ord("P")):
                            paused = not paused
                            if not paused:
                                break
                        if not paused:
                            break

                if exporter is not None:
                    exporter.write(frame)
                if pitch_exporter is not None:
                    pitch_exporter.write(pitch_img)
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
                    cmc_ms=(t_c1 - t_c0) * 1000.0,
                    cmc_features=cmc_res.feature_count,
                    cmc_inliers=cmc_res.inlier_count,
                    cmc_confidence=cmc_res.confidence,
                    cmc_reliable=cmc_res.reliable,
                    homography_valid=(state.homography_matrix is not None),
                )

                if frame_index % 25 == 0 or frame_index == reader.frame_count:
                    total_target = args.max_frames if args.max_frames > 0 else reader.frame_count
                    pct = (100.0 * frame_index / total_target) if total_target > 0 else 0.0
                    eta_s = (
                        (total_target - frame_index) / perf.average_fps
                        if perf.average_fps > 0 and total_target > frame_index
                        else 0.0
                    )
                    print(
                        f"\rCompiling: {frame_index}/{total_target} ({pct:5.1f}%) | "
                        f"{perf.current_fps:.2f} FPS | ETA: {eta_s:.1f}s   ",
                        end="",
                        flush=True,
                    )

                if user_aborted:
                    break
    finally:
        reader.release()
        if exporter is not None:
            exporter.release()
        if pitch_exporter is not None:
            pitch_exporter.release()
        if show_during_compile:
            cv2.destroyAllWindows()

    print()
    print(perf.format_report())
    if state.total_frames > 0:
        det_rate = round(state.ball_detected_frames / state.total_frames * 100.0, 2)
        print(
            f"Ball detection rate (dual-coord Kalman): {det_rate}% "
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
        summary_rows = save_telemetry_json(
            telemetry_path, args, reader, perf, state, tactical_engine=tactical_engine
        )
        if summary_rows:
            print("\n=== Top-5 Calibrated Player Metrics (from Pitch Coordinates) ===")
            for r in summary_rows[:5]:
                print(
                    f"  #{r['track_id']:<3d} ({r['team']:6s}) | "
                    f"dist={r['distance_m']:5.1f} m | avg={r['avg_speed_kmh']:4.1f} km/h | "
                    f"max={r['max_speed_kmh']:4.1f} km/h | thirds D/M/A={r['def_third_pct']:.0f}/{r['mid_third_pct']:.0f}/{r['att_third_pct']:.0f}%"
                )

    if getattr(args, "dashboard", False) and not args.no_telemetry:
        from dashboard import launch_dashboard
        launch_dashboard(Path("outputs") / f"{stem}_telemetry.json", open_browser=not args.no_display)

    if (
        not user_aborted
        and output_path is not None
        and not args.no_display
        and not args.no_play
    ):
        pitch_out_path = str(Path(output_path).with_name(f"{stem}_minipitch.mp4"))
        print(f"Launching synchronized 1x normal-speed replay ({reader.fps:.2f} FPS): {output_path}")
        play_exported_video(output_path, args.display_width, minipitch_path=pitch_out_path)


if __name__ == "__main__":
    main()
