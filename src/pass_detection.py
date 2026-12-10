"""Phase 4: Explainable Rule-Based Pass Detection and Filtered Pass Network Builder."""

import math
from typing import Any

from event_models import BallAssociation, BallObservation, PassEvent


class PassDetector:
    """Detects and classifies candidate passes using ball kinematics + controller transitions.

    Transitions require clear departure from a confirmed controlling passer, spatial displacement
    (>= min_pass_distance_m), temporal bounds, and non-trivial ball tracking coverage.
    """

    def __init__(
        self,
        fps: float = 30.0,
        min_pass_distance_m: float = 2.2,
        min_pass_duration_s: float = 0.14,
        max_pass_duration_s: float = 4.5,
        departure_radius_m: float = 2.4,
    ):
        self.fps = max(1.0, float(fps))
        self.min_pass_distance_m = min_pass_distance_m
        self.min_pass_duration_s = min_pass_duration_s
        self.max_pass_duration_s = max_pass_duration_s
        self.departure_radius_m = departure_radius_m

        self.events: list[PassEvent] = []
        self._event_seq = 0
        self._pending: dict[str, Any] | None = None
        self._last_ctrl: dict[str, Any] | None = None

    def _finish_pending(
        self,
        classification: str,
        end_obs: BallObservation,
        end_assoc: BallAssociation,
        conf_penalty: float = 1.0,
        extra_reason: str = "",
    ):
        pend = self._pending
        if pend is None:
            return
        self._pending = None
        self._last_ctrl = None

        dur_s = max(1.0 / self.fps, (end_obs.frame - pend["start_frame"]) / self.fps)
        total_span = max(1, end_obs.frame - pend["start_frame"] + 1)
        cov = min(1.0, pend["real_ball_frames"] / float(total_span))
        start_xy = pend["start_xy"]
        end_xy = end_obs.pitch_xy or pend["last_valid_xy"]
        dist_m = (
            math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])
            if (start_xy is not None and end_xy is not None)
            else None
        )

        # Ignore tiny same-area touches / tackles unless clearly displaced
        if dist_m is not None and dist_m < self.min_pass_distance_m and classification in ("COMPLETED_PASS", "INTERCEPTED_PASS"):
            return
        if dur_s < self.min_pass_duration_s and classification in ("COMPLETED_PASS", "INTERCEPTED_PASS"):
            return

        # Downgrade low-coverage pitch-uncertain events rather than claiming confident COMPLETED_PASS
        if classification == "COMPLETED_PASS" and (cov < 0.35 or start_xy is None or end_xy is None):
            classification = "POTENTIAL_PASS"
            conf_penalty *= 0.65

        raw_conf = min(0.96, (0.35 + 0.45 * cov + 0.20 * min(1.0, end_assoc.confidence)) * conf_penalty)
        if classification == "UNKNOWN":
            raw_conf = min(raw_conf, 0.30)

        self._event_seq += 1
        reason = f"from #{pend['passer_id']}(T{pend['team_id']}) -> " + (
            f"#{end_assoc.player_id}(T{end_assoc.team_id})"
            if end_assoc.player_id is not None
            else end_assoc.state
        )
        if dist_m is not None:
            reason += f", d={dist_m:.1f}m, dt={dur_s:.2f}s, cov={cov:.0%}"
        if extra_reason:
            reason += f" [{extra_reason}]"

        self.events.append(
            PassEvent(
                event_id=f"PASS_{self._event_seq:03d}",
                frame=pend["start_frame"],
                timestamp_s=round(pend["start_frame"] / self.fps, 3),
                start_frame=pend["start_frame"],
                end_frame=end_obs.frame,
                start_time_s=round(pend["start_frame"] / self.fps, 3),
                end_time_s=round(end_obs.frame / self.fps, 3),
                passer_id=pend["passer_id"],
                receiver_id=end_assoc.player_id if classification in ("COMPLETED_PASS", "INTERCEPTED_PASS", "POTENTIAL_PASS") else None,
                team_id=pend["team_id"],
                receiver_team_id=end_assoc.team_id,
                start_pitch_xy=(round(start_xy[0], 2), round(start_xy[1], 2)) if start_xy else None,
                end_pitch_xy=(round(end_xy[0], 2), round(end_xy[1], 2)) if end_xy else None,
                distance_m=round(dist_m, 2) if dist_m is not None else None,
                duration_s=round(dur_s, 3),
                ball_coverage_ratio=round(cov, 3),
                confidence=round(raw_conf, 3),
                classification=classification,
                evidence=reason,
                valid=(classification != "UNKNOWN" and raw_conf >= 0.25),
            )
        )

    def update(self, ball_obs: BallObservation, assoc: BallAssociation) -> PassEvent | None:
        """Process current frame ball & association state and emit newly completed pass event if any."""
        before_n = len(self.events)

        if self._pending is not None:
            pend = self._pending
            if ball_obs.is_real_detection:
                pend["real_ball_frames"] += 1
            if ball_obs.pitch_xy is not None:
                pend["last_valid_xy"] = ball_obs.pitch_xy

            elapsed_s = (ball_obs.frame - pend["start_frame"]) / self.fps

            # 1. Timeout -> INCOMPLETE_PASS or UNKNOWN depending on ball visibility
            if elapsed_s > self.max_pass_duration_s:
                cov = pend["real_ball_frames"] / max(1, ball_obs.frame - pend["start_frame"] + 1)
                cls = "INCOMPLETE_PASS" if cov >= 0.35 else "UNKNOWN"
                self._finish_pending(cls, ball_obs, assoc, conf_penalty=0.75, extra_reason="timeout_no_control")
            # 2. A player takes clean CONTROLLED possession
            elif assoc.state == "CONTROLLED" and assoc.player_id is not None and assoc.player_id != pend["passer_id"]:
                if assoc.team_id is not None and pend["team_id"] is not None:
                    if assoc.team_id == pend["team_id"]:
                        self._finish_pending("COMPLETED_PASS", ball_obs, assoc)
                    else:
                        self._finish_pending("INTERCEPTED_PASS", ball_obs, assoc, conf_penalty=0.92)
                else:
                    self._finish_pending("POTENTIAL_PASS", ball_obs, assoc, conf_penalty=0.65, extra_reason="team_unknown")
            # 3. Same passer re-collects close ball -> dribble, cancel pending pass
            elif assoc.state == "CONTROLLED" and assoc.player_id == pend["passer_id"]:
                sx, lx = pend["start_xy"], pend["last_valid_xy"]
                if sx is not None and lx is not None and math.hypot(lx[0] - sx[0], lx[1] - sx[1]) < self.departure_radius_m:
                    self._pending = None
            # 4. Extended missing ball gap -> terminate cautiously as UNKNOWN / INCOMPLETE
            elif ball_obs.consecutive_missing > max(10, int(round(self.fps * 0.75))):
                self._finish_pending("UNKNOWN", ball_obs, assoc, conf_penalty=0.5, extra_reason="ball_lost_mid_flight")

        # Start or refresh active controller / departure watcher
        if assoc.state == "CONTROLLED" and assoc.player_id is not None and assoc.team_id in (0, 1):
            self._last_ctrl = {
                "frame": ball_obs.frame,
                "player_id": assoc.player_id,
                "team_id": assoc.team_id,
                "xy": ball_obs.pitch_xy,
                "ball_real": ball_obs.is_real_detection,
            }
        elif self._pending is None and self._last_ctrl is not None:
            # Did ball cleanly leave the last controlling player?
            gap_s = (ball_obs.frame - self._last_ctrl["frame"]) / self.fps
            if gap_s <= 0.45 and assoc.state in ("LOOSE", "CONTESTED") and ball_obs.is_real_detection:
                lxy = self._last_ctrl["xy"]
                cxy = ball_obs.pitch_xy
                # Require ball separation >= 0.8m (or image loose confirmation) before opening candidate pass
                sep_ok = (lxy is None or cxy is None or math.hypot(cxy[0] - lxy[0], cxy[1] - lxy[1]) >= 0.8)
                if sep_ok:
                    self._pending = {
                        "start_frame": self._last_ctrl["frame"],
                        "passer_id": self._last_ctrl["player_id"],
                        "team_id": self._last_ctrl["team_id"],
                        "start_xy": lxy,
                        "last_valid_xy": cxy or lxy,
                        "real_ball_frames": 1 + (1 if self._last_ctrl["ball_real"] else 0),
                    }
            elif gap_s > 0.65:
                self._last_ctrl = None

        return self.events[-1] if len(self.events) > before_n else None


class PassNetworkBuilder:
    """Constructs confidence-filtered Team A & Team B pass networks from tracked positions & events."""

    @staticmethod
    def build(
        events: list[PassEvent],
        player_mean_positions: dict[int, tuple[float, float]],
        player_teams: dict[int, int],
        min_confidence: float = 0.45,
    ) -> dict[str, Any]:
        nodes: dict[int, dict[str, Any]] = {}
        for tid, pos in player_mean_positions.items():
            team = player_teams.get(tid)
            if team not in (0, 1):
                continue
            nodes[tid] = {
                "player_id": tid,
                "team": "Team A" if team == 0 else "Team B",
                "team_id": team,
                "x_m": round(pos[0], 2),
                "y_m": round(pos[1], 2),
                "passes_attempted": 0,
                "passes_completed": 0,
                "passes_received": 0,
            }

        edge_map: dict[tuple[int, int, int], dict[str, Any]] = {}
        filtered_out = 0
        for ev in events:
            if ev.confidence < min_confidence:
                filtered_out += 1
                continue
            if ev.passer_id is None or ev.team_id not in (0, 1):
                continue
            if ev.passer_id in nodes:
                nodes[ev.passer_id]["passes_attempted"] += 1

            if ev.classification in ("COMPLETED_PASS", "POTENTIAL_PASS") and ev.receiver_id is not None:
                is_completed = ev.classification == "COMPLETED_PASS"
                if is_completed and ev.passer_id in nodes:
                    nodes[ev.passer_id]["passes_completed"] += 1
                if is_completed and ev.receiver_id in nodes:
                    nodes[ev.receiver_id]["passes_received"] += 1

                key = (ev.team_id, ev.passer_id, ev.receiver_id)
                edge = edge_map.setdefault(
                    key,
                    {
                        "team_id": ev.team_id,
                        "team": "Team A" if ev.team_id == 0 else "Team B",
                        "from_id": ev.passer_id,
                        "to_id": ev.receiver_id,
                        "completed_count": 0,
                        "uncertain_count": 0,
                        "total_count": 0,
                        "conf_sum": 0.0,
                    },
                )
                if is_completed:
                    edge["completed_count"] += 1
                else:
                    edge["uncertain_count"] += 1
                edge["total_count"] += 1
                edge["conf_sum"] += ev.confidence

        edges = []
        for e in edge_map.values():
            edges.append(
                {
                    "team_id": e["team_id"],
                    "team": e["team"],
                    "from_id": e["from_id"],
                    "to_id": e["to_id"],
                    "completed_count": e["completed_count"],
                    "uncertain_count": e["uncertain_count"],
                    "total_count": e["total_count"],
                    "avg_confidence": round(e["conf_sum"] / max(1, e["total_count"]), 3),
                }
            )
        edges.sort(key=lambda item: (item["team_id"], -item["total_count"]))
        return {
            "min_confidence": min_confidence,
            "filtered_low_conf_events": filtered_out,
            "nodes": sorted(nodes.values(), key=lambda n: (n["team_id"], n["player_id"])),
            "edges": edges,
        }
