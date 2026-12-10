"""Phase 7: Explainable Temporal Tactical State Machine."""

from collections import deque
import math
from typing import Any

from event_models import BallObservation, PossessionFrame, TacticalStateSegment, TeamShapeSnapshot


class TacticalStateEstimator:
    """Classifies each team's phase of play with hysteresis:
    ATTACKING, DEFENDING, ATTACKING_TRANSITION, DEFENSIVE_TRANSITION, SET_PIECE_OR_RESTART, UNKNOWN.
    """

    def __init__(self, fps: float = 30.0, min_state_hold_s: float = 0.45):
        self.fps = max(1.0, float(fps))
        self.min_hold_frames = max(4, int(round(self.fps * min_state_hold_s)))
        self._ball_hist: deque[tuple[int, float, float]] = deque(maxlen=max(6, int(round(self.fps * 0.6))))
        self._centroid_hist: dict[int, deque[tuple[int, float]]] = {
            0: deque(maxlen=max(6, int(round(self.fps * 0.6)))),
            1: deque(maxlen=max(6, int(round(self.fps * 0.6)))),
        }
        self._static_ball_frames: int = 0
        self._prev_static_xy: tuple[float, float] | None = None

        self._cur_state: dict[int, str] = {0: "UNKNOWN", 1: "UNKNOWN"}
        self._pending_state: dict[int, tuple[str, int]] = {}
        self.frame_states: dict[int, list[tuple[int, float, str, float, str]]] = {0: [], 1: []}

    def _compute_vx_mps(self, hist: deque) -> float | None:
        if len(hist) < 2:
            return None
        f0, x0 = hist[0][0], hist[0][1]
        f1, x1 = hist[-1][0], hist[-1][1]
        dt = (f1 - f0) / self.fps
        if dt < 0.08:
            return None
        return (x1 - x0) / dt

    def _evaluate_team(
        self,
        team_id: int,
        frame: int,
        timestamp_s: float,
        poss: PossessionFrame,
        ball_obs: BallObservation,
        shape: TeamShapeSnapshot,
        attack_dir: int,
    ) -> tuple[str, float, str]:
        if poss.possession_state == "UNKNOWN" or not shape.valid or shape.centroid_xy_m is None or attack_dir == 0:
            reason = (
                "attack_dir_unknown" if attack_dir == 0
                else ("shape_unavailable" if not shape.valid else "possession_unknown")
            )
            return "UNKNOWN", 0.0, reason

        self._centroid_hist[team_id].append((frame, shape.centroid_xy_m[0]))
        cx_rel = shape.centroid_xy_m[0] if attack_dir == 1 else (105.0 - shape.centroid_xy_m[0])
        bx_rel = (
            (ball_obs.pitch_xy[0] if attack_dir == 1 else (105.0 - ball_obs.pitch_xy[0]))
            if ball_obs.pitch_xy is not None
            else None
        )

        raw_bvx = self._compute_vx_mps(self._ball_hist)
        bvx_rel = (raw_bvx * attack_dir) if raw_bvx is not None else 0.0
        raw_cvx = self._compute_vx_mps(self._centroid_hist[team_id])
        cvx_rel = (raw_cvx * attack_dir) if raw_cvx is not None else 0.0

        # Static ball restart detection (>= ~1.5s stationary ball)
        if self._static_ball_frames >= max(15, int(round(self.fps * 1.5))):
            return (
                "SET_PIECE_OR_RESTART",
                0.68,
                f"stationary_ball_{self._static_ball_frames / self.fps:.1f}s(cx_rel={cx_rel:.1f}m)",
            )

        team_tag = "TEAM_A" if team_id == 0 else "TEAM_B"
        has_poss = poss.possession_state == team_tag
        opp_poss = poss.possession_state in ("TEAM_A", "TEAM_B") and not has_poss

        if has_poss:
            # Distinguishes sustained attacking territorial progression vs quick transitional surge
            if bvx_rel >= 2.2 or cvx_rel >= 1.4:
                return (
                    "ATTACKING_TRANSITION",
                    round(min(0.90, 0.55 + 0.35 * poss.confidence), 3),
                    f"poss+{team_tag}, prog(bv={bvx_rel:+.1f}m/s,cv={cvx_rel:+.1f}m/s)",
                )
            if (bx_rel is not None and bx_rel >= 52.5) or cx_rel >= 54.0:
                return (
                    "ATTACKING",
                    round(min(0.92, 0.60 + 0.32 * poss.confidence), 3),
                    f"poss+{team_tag}, opp_half(bx_rel={bx_rel if bx_rel else cx_rel:.1f}m)",
                )
            # In possession inside own deep half while moving slowly -> cautious build-up/transition rather than claiming full attack
            return (
                "ATTACKING_TRANSITION",
                round(min(0.75, 0.45 + 0.25 * poss.confidence), 3),
                f"poss+{team_tag}_own_half_buildup(cx_rel={cx_rel:.1f}m)",
            )

        if opp_poss:
            if bvx_rel <= -2.2 or cvx_rel <= -1.4:
                return (
                    "DEFENSIVE_TRANSITION",
                    round(min(0.90, 0.55 + 0.35 * poss.confidence), 3),
                    f"opp_poss, retreat(bv={bvx_rel:+.1f}m/s,cv={cvx_rel:+.1f}m/s)",
                )
            return (
                "DEFENDING",
                round(min(0.90, 0.58 + 0.30 * poss.confidence), 3),
                f"opp_poss, block(cx_rel={cx_rel:.1f}m,W={shape.width_m}m)",
            )

        # Contested / Loose ball: infer transition bias from movement direction or remain UNKNOWN if static
        if poss.possession_state == "CONTESTED":
            return (
                "DEFENSIVE_TRANSITION" if (bx_rel is not None and bx_rel < 45.0) else "ATTACKING_TRANSITION",
                0.45,
                f"contested_ball(bx_rel={bx_rel if bx_rel else -1:.1f}m)",
            )
        return "UNKNOWN", 0.25, f"loose_neutral_ball(bx_rel={bx_rel if bx_rel else -1:.1f}m)"

    def update(
        self,
        frame: int,
        timestamp_s: float,
        poss: PossessionFrame,
        ball_obs: BallObservation,
        shape_a: TeamShapeSnapshot,
        shape_b: TeamShapeSnapshot,
        attack_dir_a: int,
        attack_dir_b: int,
    ) -> tuple[str, str]:
        if ball_obs.pitch_xy is not None:
            bx, by = ball_obs.pitch_xy
            self._ball_hist.append((frame, bx, by))
            if self._prev_static_xy is not None and math.hypot(bx - self._prev_static_xy[0], by - self._prev_static_xy[1]) <= 0.45:
                self._static_ball_frames += 1
            else:
                self._static_ball_frames = 1
                self._prev_static_xy = (bx, by)
        else:
            self._static_ball_frames = 0
            self._prev_static_xy = None

        out = {}
        for tid, shp, adir in ((0, shape_a, attack_dir_a), (1, shape_b, attack_dir_b)):
            raw_state, raw_conf, raw_ev = self._evaluate_team(tid, frame, timestamp_s, poss, ball_obs, shp, adir)
            cur = self._cur_state[tid]
            if raw_state == cur:
                self._pending_state.pop(tid, None)
                final_s, final_c, final_ev = raw_state, raw_conf, raw_ev
            else:
                pend_s, pend_n = self._pending_state.get(tid, ("", 0))
                if pend_s == raw_state:
                    pend_n += 1
                else:
                    pend_s, pend_n = raw_state, 1
                self._pending_state[tid] = (pend_s, pend_n)
                # Unknown drops rapidly when data disappears; tactical transitions require min_hold_frames
                req = 3 if raw_state == "UNKNOWN" else self.min_hold_frames
                if pend_n >= req or cur == "UNKNOWN":
                    self._cur_state[tid] = raw_state
                    self._pending_state.pop(tid, None)
                    final_s, final_c, final_ev = raw_state, raw_conf, raw_ev
                else:
                    final_s, final_c, final_ev = cur, round(raw_conf * 0.7, 3), f"hysteresis({pend_n}/{req}): {raw_ev}"

            self.frame_states[tid].append((frame, timestamp_s, final_s, final_c, final_ev))
            out[tid] = final_s
        return out[0], out[1]

    def build_segments(self) -> list[TacticalStateSegment]:
        """Compress per-frame tactical states into contiguous timeline segments."""
        segments: list[TacticalStateSegment] = []
        seg_idx = 0
        dt = 1.0 / self.fps
        for tid in (0, 1):
            rows = self.frame_states[tid]
            if not rows:
                continue
            f0, t0, s0, c0, ev0 = rows[0]
            confs = [c0]
            prev_f, prev_t = f0, t0
            for f, t, st, cf, ev in rows[1:]:
                if st == s0:
                    confs.append(cf)
                    prev_f, prev_t, ev0 = f, t, ev
                else:
                    seg_idx += 1
                    segments.append(
                        TacticalStateSegment(
                            event_id=f"TAC_{seg_idx:03d}",
                            team_id=tid,
                            state=s0,
                            start_frame=f0,
                            end_frame=prev_f,
                            start_time_s=round(t0, 2),
                            end_time_s=round(prev_t, 2),
                            duration_s=round(max(dt, prev_t - t0 + dt), 2),
                            confidence=round(sum(confs) / len(confs), 3),
                            evidence=ev0,
                        )
                    )
                    f0, t0, s0, ev0 = f, t, st, ev
                    confs = [cf]
                    prev_f, prev_t = f, t
            seg_idx += 1
            segments.append(
                TacticalStateSegment(
                    event_id=f"TAC_{seg_idx:03d}",
                    team_id=tid,
                    state=s0,
                    start_frame=f0,
                    end_frame=prev_f,
                    start_time_s=round(t0, 2),
                    end_time_s=round(prev_t, 2),
                    duration_s=round(max(dt, prev_t - t0 + dt), 2),
                    confidence=round(sum(confs) / len(confs), 3),
                    evidence=ev0,
                )
            )
        return segments
