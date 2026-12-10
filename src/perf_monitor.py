"""Performance monitoring utilities for the Football Analytics pipeline."""

from collections import deque
import time
import torch


class PerformanceMonitor:
    """Tracks per-stage latencies, rolling processing FPS, and system metadata."""

    def __init__(
        self,
        source_fps: float,
        player_imgsz: int,
        ball_imgsz: int,
        pitch_imgsz: int,
        use_fp16: bool,
        tracker_name: str,
        update_interval: int = 10,
        rolling_window: int = 30,
    ):
        self.source_fps = float(source_fps) if source_fps and source_fps > 0 else 30.0
        self.player_imgsz = player_imgsz
        self.ball_imgsz = ball_imgsz
        self.pitch_imgsz = pitch_imgsz
        self.use_fp16 = use_fp16
        self.tracker_name = tracker_name
        self.update_interval = max(1, update_interval)

        self.cuda_available = torch.cuda.is_available()
        self.device_name = (
            torch.cuda.get_device_name(0) if self.cuda_available else "CPU"
        )

        self.total_frames = 0
        self.measured_frames = 0
        self.warmup_frames = 0

        self._recent_frame_times = deque(maxlen=rolling_window)
        self._sum_stage_ms = {
            "read": 0.0,
            "player": 0.0,
            "ball": 0.0,
            "pitch": 0.0,
            "cmc": 0.0,
            "analytics": 0.0,
            "draw": 0.0,
            "write_display": 0.0,
            "total": 0.0,
        }
        self._pitch_runs = 0
        self._cmc_features = 0
        self._cmc_inliers = 0
        self._cmc_conf_sum = 0.0
        self._cmc_reliable_frames = 0
        self._homography_valid_frames = 0

        self.current_fps = 0.0
        self.average_fps = 0.0
        self.last_snapshot = {
            "player_ms": 0.0,
            "ball_ms": 0.0,
            "pitch_ms": 0.0,
            "total_ms": 0.0,
        }
        self._bench_start = None

    def start_measurement(self):
        """Start or reset the overall benchmark timer (called after warm-up)."""
        self._bench_start = time.perf_counter()

    def record_frame(
        self,
        read_ms: float,
        player_ms: float,
        ball_ms: float,
        pitch_ms: float,
        pitch_ran: bool,
        analytics_ms: float,
        draw_ms: float,
        write_display_ms: float,
        total_ms: float,
        is_warmup: bool = False,
        cmc_ms: float = 0.0,
        cmc_features: int = 0,
        cmc_inliers: int = 0,
        cmc_confidence: float = 0.0,
        cmc_reliable: bool = False,
        homography_valid: bool = False,
    ):
        """Record timings for one processed frame."""
        self.total_frames += 1
        if is_warmup:
            self.warmup_frames += 1
            return

        if self._bench_start is None:
            self._bench_start = time.perf_counter()

        self.measured_frames += 1
        if pitch_ran:
            self._pitch_runs += 1

        self._recent_frame_times.append(total_ms)
        self._sum_stage_ms["read"] += read_ms
        self._sum_stage_ms["player"] += player_ms
        self._sum_stage_ms["ball"] += ball_ms
        self._sum_stage_ms["pitch"] += pitch_ms
        self._sum_stage_ms["cmc"] += cmc_ms
        self._sum_stage_ms["analytics"] += analytics_ms
        self._sum_stage_ms["draw"] += draw_ms
        self._sum_stage_ms["write_display"] += write_display_ms
        self._sum_stage_ms["total"] += total_ms

        self._cmc_features += cmc_features
        self._cmc_inliers += cmc_inliers
        self._cmc_conf_sum += cmc_confidence
        if cmc_reliable:
            self._cmc_reliable_frames += 1
        if homography_valid:
            self._homography_valid_frames += 1

        if (
            self.measured_frames == 1
            or self.measured_frames % self.update_interval == 0
        ):
            recent_avg_ms = sum(self._recent_frame_times) / len(
                self._recent_frame_times
            )
            self.current_fps = 1000.0 / recent_avg_ms if recent_avg_ms > 0 else 0.0
            avg_total_ms = self._sum_stage_ms["total"] / self.measured_frames
            self.average_fps = 1000.0 / avg_total_ms if avg_total_ms > 0 else 0.0
            self.last_snapshot = {
                "player_ms": player_ms,
                "ball_ms": ball_ms,
                "pitch_ms": pitch_ms,
                "total_ms": total_ms,
            }

    def get_summary(self) -> dict:
        """Return aggregated performance statistics."""
        n = max(1, self.measured_frames)
        elapsed_s = (
            time.perf_counter() - self._bench_start
            if self._bench_start is not None
            else 0.0
        )
        avg_total_ms = self._sum_stage_ms["total"] / n
        return {
            "source_fps": self.source_fps,
            "total_frames": self.total_frames,
            "measured_frames": self.measured_frames,
            "warmup_frames": self.warmup_frames,
            "elapsed_s": elapsed_s,
            "current_fps": self.current_fps,
            "average_fps": 1000.0 / avg_total_ms if avg_total_ms > 0 else 0.0,
            "wall_fps": self.measured_frames / elapsed_s if elapsed_s > 0 else 0.0,
            "avg_read_ms": self._sum_stage_ms["read"] / n,
            "avg_player_ms": self._sum_stage_ms["player"] / n,
            "avg_ball_ms": self._sum_stage_ms["ball"] / n,
            "avg_pitch_ms": self._sum_stage_ms["pitch"] / n,
            "avg_pitch_when_run_ms": (
                self._sum_stage_ms["pitch"] / max(1, self._pitch_runs)
            ),
            "pitch_runs": self._pitch_runs,
            "avg_cmc_ms": self._sum_stage_ms["cmc"] / n,
            "avg_cmc_features": self._cmc_features / n,
            "avg_cmc_inliers": self._cmc_inliers / n,
            "avg_cmc_confidence": self._cmc_conf_sum / n,
            "cmc_reliable_pct": 100.0 * self._cmc_reliable_frames / n,
            "homography_valid_pct": 100.0 * self._homography_valid_frames / n,
            "avg_analytics_ms": self._sum_stage_ms["analytics"] / n,
            "avg_draw_ms": self._sum_stage_ms["draw"] / n,
            "avg_write_display_ms": self._sum_stage_ms["write_display"] / n,
            "avg_total_ms": avg_total_ms,
            "cuda_available": self.cuda_available,
            "device_name": self.device_name,
            "use_fp16": self.use_fp16,
            "player_imgsz": self.player_imgsz,
            "ball_imgsz": self.ball_imgsz,
            "pitch_imgsz": self.pitch_imgsz,
            "tracker": self.tracker_name,
        }

    def format_report(self) -> str:
        """Format a readable multi-line summary report."""
        s = self.get_summary()
        realtime_ratio = (
            s["average_fps"] / s["source_fps"] if s["source_fps"] > 0 else 0.0
        )
        lines = [
            "=== Performance Summary ===",
            f"Device          : {s['device_name']} (CUDA={s['cuda_available']}, FP16={s['use_fp16']})",
            f"Inference sizes : player={s['player_imgsz']}, ball={s['ball_imgsz']}, pitch={s['pitch_imgsz']} | tracker={s['tracker']}",
            f"Source video FPS: {s['source_fps']:.2f} FPS",
            f"Frames processed: {s['total_frames']} (measured={s['measured_frames']}, warmup={s['warmup_frames']})",
            f"Avg proc FPS    : {s['average_fps']:.2f} FPS ({realtime_ratio * 100:.1f}% of real-time)",
            f"Avg frame time  : {s['avg_total_ms']:.2f} ms",
            f"  read          : {s['avg_read_ms']:.2f} ms",
            f"  player+track  : {s['avg_player_ms']:.2f} ms",
            f"  ball          : {s['avg_ball_ms']:.2f} ms",
            f"  pitch (amort.): {s['avg_pitch_ms']:.2f} ms (ran {s['pitch_runs']}/{s['measured_frames']} frames, {s['avg_pitch_when_run_ms']:.2f} ms/run)",
            f"  camera motion : {s['avg_cmc_ms']:.2f} ms (feats={s['avg_cmc_features']:.1f}, inliers={s['avg_cmc_inliers']:.1f}, conf={s['avg_cmc_confidence']:.2f}, reliable={s['cmc_reliable_pct']:.1f}%)",
            f"  homography ok : {s['homography_valid_pct']:.1f}% of measured frames",
            f"  analytics     : {s['avg_analytics_ms']:.2f} ms",
            f"  draw          : {s['avg_draw_ms']:.2f} ms",
            f"  display/write : {s['avg_write_display_ms']:.2f} ms",
        ]
        if s["average_fps"] < s["source_fps"]:
            lines.append(
                f"Note: Live processing ({s['average_fps']:.2f} FPS) is slower than source video ({s['source_fps']:.2f} FPS); "
                "exported video still plays at normal original speed."
            )
        return "\n".join(lines)
