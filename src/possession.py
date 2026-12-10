"""Phases 2.2 & 3: Evidence-Based Ball-Player Association and Temporal Possession Estimation."""

from collections import deque
import math
from typing import Any

from event_models import BallAssociation, BallObservation, PossessionFrame, PossessionSequence


class BallPlayerAssociator:
    """Associates ball observations with nearby players using distance, kinematics, and hysteresis.

    Explicitly separates CONTROLLED, CONTESTED, LOOSE, and UNKNOWN without relying on bare proximity.
    """

    def __init__(
        self,
        fps: float = 30.0,
        control_radius_m: float = 2.35,
        release_radius_m: float = 2.85,
        contest_margin_m: float = 0.90,
        contest_max_radius_m: float = 2.65,
        max_control_ball_speed_mps: float = 16.0,
        fallback_img_radius_ratio: float = 1.45,
        min_assoc_frames: int | None = None,
    ):
        self.fps = max(1.0, float(fps))
        self.control_radius_m = control_radius_m
        self.release_radius_m = release_radius_m
        self.contest_margin_m = contest_margin_m
        self.contest_max_radius_m = contest_max_radius_m
        self.max_control_ball_speed_mps = max_control_ball_speed_mps
        self.fallback_img_radius_ratio = fallback_img_radius_ratio
        self.min_assoc_frames = min_assoc_frames if min_assoc_frames is not None else max(2, int(round(self.fps * 0.08)))

        self._prev_ball_obs: BallObservation | None = None
        self._active_controller: int | None = None
        self._active_team: int | None = None
        self._candidate_id: int | None = None
        self._candidate_streak: int = 0
        self._history: list[BallAssociation] = []

    def _compute_ball_speed_mps(self, obs: BallObservation) -> float | None:
        if self._prev_ball_obs is None or obs.pitch_xy is None or self._prev_ball_obs.pitch_xy is None:
            return None
        dt = max(1e-4, obs.timestamp_s - self._prev_ball_obs.timestamp_s)
        if dt > 0.35:
            return None
        d = math.hypot(obs.pitch_xy[0] - self._prev_ball_obs.pitch_xy[0], obs.pitch_xy[1] - self._prev_ball_obs.pitch_xy[1])
        return d / dt

    def update(
        self,
        ball_obs: BallObservation,
        players: list[dict[str, Any]],
        projection_allowed: bool = True,
    ) -> BallAssociation:
        """Estimate frame-level ball-player association state and confidence."""
        if ball_obs.tracking_status == "LOST" or ball_obs.confidence < 0.15:
            self._candidate_id = None
            self._candidate_streak = 0
            if ball_obs.consecutive_missing > max(4, int(round(self.fps * 0.25))):
                self._active_controller = None
                self._active_team = None
            self._prev_ball_obs = ball_obs
            assoc = BallAssociation(
                frame=ball_obs.frame,
                timestamp_s=ball_obs.timestamp_s,
                state="UNKNOWN",
                player_id=None,
                team_id=None,
                distance=None,
                dist_unit="none",
                confidence=0.0,
                evidence=f"ball_{ball_obs.tracking_status.lower()}(miss={ball_obs.consecutive_missing})",
                valid=False,
            )
            self._history.append(assoc)
            return assoc

        ball_speed_mps = self._compute_ball_speed_mps(ball_obs)
        self._prev_ball_obs = ball_obs

        # Prefer pitch coordinates when reliable; otherwise fall back to normalized image proximity
        use_pitch = (
            projection_allowed
            and ball_obs.pitch_xy is not None
            and ball_obs.pitch_confidence >= 0.25
        )
        candidates: list[tuple[float, int, int | None, str]] = []

        if use_pitch:
            bx, by = ball_obs.pitch_xy
            for p in players:
                role = p.get("role", p.get("label", "player"))
                if role in ("referee", "unknown"):
                    continue
                pxy = p.get("pitch_xy")
                if pxy is None:
                    continue
                tid = int(p.get("id", p.get("track_id")))
                team = p.get("team")
                d = math.hypot(bx - float(pxy[0]), by - float(pxy[1]))
                candidates.append((d, tid, team, role))
            unit = "m"
            ctrl_r = self.release_radius_m if self._active_controller is not None else self.control_radius_m
            contest_r = self.contest_max_radius_m
            contest_gap = self.contest_margin_m
        elif ball_obs.image_xy is not None:
            bx_px, by_px = ball_obs.image_xy
            for p in players:
                role = p.get("role", p.get("label", "player"))
                if role in ("referee", "unknown"):
                    continue
                bbox = p.get("bbox")
                if not bbox or len(bbox) < 4:
                    continue
                x1, y1, x2, y2 = bbox
                ph = max(20.0, float(y2 - y1))
                fx = 0.5 * (x1 + x2)
                fy = float(y2) - 0.12 * ph
                tid = int(p.get("id", p.get("track_id")))
                team = p.get("team")
                norm_d = math.hypot(bx_px - fx, by_px - fy) / ph
                candidates.append((norm_d, tid, team, role))
            unit = "px"
            ctrl_r = self.fallback_img_radius_ratio
            contest_r = self.fallback_img_radius_ratio * 1.1
            contest_gap = 0.45
        else:
            assoc = BallAssociation(
                frame=ball_obs.frame,
                timestamp_s=ball_obs.timestamp_s,
                state="UNKNOWN",
                player_id=None,
                team_id=None,
                distance=None,
                dist_unit="none",
                confidence=0.0,
                evidence="no_valid_ball_or_player_coords",
                valid=False,
            )
            self._history.append(assoc)
            return assoc

        if not candidates:
            self._candidate_id = None
            self._candidate_streak = 0
            assoc = BallAssociation(
                frame=ball_obs.frame,
                timestamp_s=ball_obs.timestamp_s,
                state="LOOSE",
                player_id=None,
                team_id=None,
                distance=None,
                dist_unit=unit,
                confidence=round(min(0.85, ball_obs.confidence * 0.9), 3),
                evidence="no_nearby_players",
                valid=True,
            )
            self._history.append(assoc)
            return assoc

        candidates.sort(key=lambda item: item[0])
        d1, tid1, team1, role1 = candidates[0]
        d2, tid2, team2, _ = candidates[1] if len(candidates) > 1 else (999.0, None, None, "")

        # High-velocity struck ball flying quickly is in flight / loose rather than newly controlled on frame 1
        fast_ball = ball_speed_mps is not None and ball_speed_mps > self.max_control_ball_speed_mps
        struck_away = ball_speed_mps is not None and ball_speed_mps > 11.5 and d1 > 1.35

        # Check CONTESTED: two opponents both close to ball
        if (
            tid2 is not None
            and team1 is not None
            and team2 is not None
            and team1 != team2
            and d1 <= contest_r
            and d2 <= contest_r
            and (d2 - d1) <= contest_gap
        ):
            self._candidate_id = None
            self._candidate_streak = 0
            conf = round(max(0.35, min(0.90, ball_obs.confidence * 0.85 * (1.0 - d1 / (contest_r * 2.0)))), 3)
            assoc = BallAssociation(
                frame=ball_obs.frame,
                timestamp_s=ball_obs.timestamp_s,
                state="CONTESTED",
                player_id=tid1,
                team_id=None,
                distance=round(d1, 3),
                dist_unit=unit,
                confidence=conf,
                runner_up_id=tid2,
                runner_up_dist=round(d2, 3),
                evidence=f"duel #{tid1}(T{team1})@{d1:.2f}{unit} vs #{tid2}(T{team2})@{d2:.2f}{unit}",
                valid=True,
            )
            self._history.append(assoc)
            return assoc

        # Effective control radius tighter if ball wasn't already controlled by tid1
        eff_ctrl_r = self.release_radius_m if (use_pitch and tid1 == self._active_controller) else (self.control_radius_m if use_pitch else ctrl_r)

        if d1 <= eff_ctrl_r and not (fast_ball and tid1 != self._active_controller) and not (struck_away and tid1 == self._active_controller):
            if tid1 == self._active_controller:
                self._candidate_id = tid1
                self._candidate_streak += 1
                conf = round(max(0.45, min(0.98, ball_obs.confidence * (0.95 - 0.15 * (d1 / eff_ctrl_r)))), 3)
                assoc = BallAssociation(
                    frame=ball_obs.frame,
                    timestamp_s=ball_obs.timestamp_s,
                    state="CONTROLLED",
                    player_id=tid1,
                    team_id=team1 if role1 == "player" else None,
                    distance=round(d1, 3),
                    dist_unit=unit,
                    confidence=conf,
                    runner_up_id=tid2,
                    runner_up_dist=round(d2, 3) if tid2 is not None else None,
                    evidence=f"maintained_ctrl #{tid1}@{d1:.2f}{unit}" + ("" if use_pitch else " (img_fallback)"),
                    valid=True,
                )
                self._history.append(assoc)
                return assoc

            # Hysteresis promotion for a new controller
            if tid1 == self._candidate_id:
                self._candidate_streak += 1
            else:
                self._candidate_id = tid1
                self._candidate_streak = 1

            if self._candidate_streak >= self.min_assoc_frames:
                self._active_controller = tid1
                self._active_team = team1 if role1 == "player" else None
                conf = round(max(0.40, min(0.95, ball_obs.confidence * (0.90 - 0.15 * (d1 / eff_ctrl_r)))), 3)
                assoc = BallAssociation(
                    frame=ball_obs.frame,
                    timestamp_s=ball_obs.timestamp_s,
                    state="CONTROLLED",
                    player_id=tid1,
                    team_id=self._active_team,
                    distance=round(d1, 3),
                    dist_unit=unit,
                    confidence=conf,
                    runner_up_id=tid2,
                    runner_up_dist=round(d2, 3) if tid2 is not None else None,
                    evidence=f"acquired_ctrl #{tid1}@{d1:.2f}{unit} (streak={self._candidate_streak})",
                    valid=True,
                )
                self._history.append(assoc)
                return assoc
            else:
                # Provisional loose transition until confirmation streak finishes
                assoc = BallAssociation(
                    frame=ball_obs.frame,
                    timestamp_s=ball_obs.timestamp_s,
                    state="LOOSE",
                    player_id=tid1,
                    team_id=team1 if role1 == "player" else None,
                    distance=round(d1, 3),
                    dist_unit=unit,
                    confidence=round(ball_obs.confidence * 0.55, 3),
                    evidence=f"approaching #{tid1}@{d1:.2f}{unit} ({self._candidate_streak}/{self.min_assoc_frames})",
                    valid=True,
                )
                self._history.append(assoc)
                return assoc

        # Ball outside control radius -> LOOSE (keep _active_controller cleared if clearly far)
        self._candidate_id = None
        self._candidate_streak = 0
        if d1 > eff_ctrl_r * 1.15 or fast_ball:
            self._active_controller = None
            self._active_team = None
        assoc = BallAssociation(
            frame=ball_obs.frame,
            timestamp_s=ball_obs.timestamp_s,
            state="LOOSE",
            player_id=None,
            team_id=None,
            distance=round(d1, 3),
            dist_unit=unit,
            confidence=round(max(0.30, min(0.92, ball_obs.confidence * 0.85)), 3),
            runner_up_id=tid1,
            runner_up_dist=round(d1, 3),
            evidence=f"nearest=#{tid1}@{d1:.2f}{unit}" + (f",v={ball_speed_mps:.1f}m/s" if ball_speed_mps else ""),
            valid=True,
        )
        self._history.append(assoc)
        return assoc


class PossessionEstimator:
    """Temporal possession state machine with hysteresis, short occlusion bridging, and exact accounting."""

    def __init__(
        self,
        fps: float = 30.0,
        min_control_frames: int | None = None,
        switch_hysteresis_frames: int | None = None,
        max_short_occlusion_s: float = 0.35,
    ):
        self.fps = max(1.0, float(fps))
        self.min_control_frames = min_control_frames if min_control_frames is not None else max(3, int(round(self.fps * 0.10)))
        self.switch_hysteresis_frames = switch_hysteresis_frames if switch_hysteresis_frames is not None else max(3, int(round(self.fps * 0.14)))
        self.max_short_occlusion_frames = max(3, int(round(self.fps * max_short_occlusion_s)))

        self.frames: list[PossessionFrame] = []
        self._current_state: str = "UNKNOWN"  # TEAM_A, TEAM_B, CONTESTED, LOOSE, UNKNOWN
        self._last_team_state: str | None = None
        self._pending_state: str | None = None
        self._pending_streak: int = 0
        self._unknown_streak: int = 0
        self._loose_streak: int = 0
        self._state_counts: dict[str, int] = {
            "TEAM_A": 0,
            "TEAM_B": 0,
            "CONTESTED": 0,
            "LOOSE": 0,
            "UNKNOWN": 0,
        }

    def update(self, assoc: BallAssociation) -> PossessionFrame:
        """Advance temporal possession state machine by 1 frame."""
        raw_state = "UNKNOWN"
        if assoc.state == "CONTROLLED" and assoc.team_id in (0, 1):
            raw_state = "TEAM_A" if assoc.team_id == 0 else "TEAM_B"
        elif assoc.state == "CONTESTED":
            raw_state = "CONTESTED"
        elif assoc.state == "LOOSE":
            raw_state = "LOOSE"

        out_state = self._current_state
        conf = assoc.confidence
        ev = assoc.evidence

        if raw_state in ("TEAM_A", "TEAM_B"):
            self._unknown_streak = 0
            self._loose_streak = 0
            if self._current_state == raw_state:
                self._pending_state = None
                self._pending_streak = 0
                out_state = raw_state
            elif self._current_state in ("TEAM_A", "TEAM_B") and self._current_state != raw_state:
                # Require full switch hysteresis to flip Team A <-> Team B
                if self._pending_state == raw_state:
                    self._pending_streak += 1
                else:
                    self._pending_state = raw_state
                    self._pending_streak = 1
                if self._pending_streak >= self.switch_hysteresis_frames:
                    out_state = raw_state
                    self._pending_state = None
                    self._pending_streak = 0
                else:
                    out_state = self._current_state
                    conf = round(conf * 0.65, 3)
                    ev = f"switch_hysteresis({self._pending_streak}/{self.switch_hysteresis_frames}): {assoc.evidence}"
            else:
                # Entering possession from UNKNOWN / LOOSE / CONTESTED
                req = 1 if self._last_team_state == raw_state else self.min_control_frames
                if self._pending_state == raw_state:
                    self._pending_streak += 1
                else:
                    self._pending_state = raw_state
                    self._pending_streak = 1
                if self._pending_streak >= req:
                    out_state = raw_state
                    self._pending_state = None
                    self._pending_streak = 0
                else:
                    out_state = "LOOSE" if self._current_state == "LOOSE" else "UNKNOWN"
                    conf = round(conf * 0.6, 3)

        elif raw_state == "CONTESTED":
            self._unknown_streak = 0
            self._loose_streak = 0
            self._pending_state = None
            self._pending_streak = 0
            out_state = "CONTESTED"

        elif raw_state == "LOOSE":
            self._unknown_streak = 0
            self._pending_state = None
            self._pending_streak = 0
            self._loose_streak += 1
            # Keep short pass flight (< ~0.4s) bridging cleanly unless ball stays loose beyond threshold
            max_pass_bridge = max(4, int(round(self.fps * 0.40)))
            if self._current_state in ("TEAM_A", "TEAM_B") and self._loose_streak <= max_pass_bridge:
                out_state = self._current_state
                conf = round(conf * 0.72, 3)
                ev = f"in_possession_ball_travel({self._loose_streak}/{max_pass_bridge}): {assoc.evidence}"
            else:
                out_state = "LOOSE"

        else:  # UNKNOWN (missing ball / invalid scene)
            self._pending_state = None
            self._pending_streak = 0
            self._unknown_streak += 1
            if self._current_state in ("TEAM_A", "TEAM_B") and self._unknown_streak <= self.max_short_occlusion_frames:
                out_state = self._current_state
                conf = round(max(0.20, 0.55 * (1.0 - self._unknown_streak / (self.max_short_occlusion_frames + 1))), 3)
                ev = f"short_occlusion_bridge({self._unknown_streak}/{self.max_short_occlusion_frames})"
            else:
                out_state = "UNKNOWN"
                conf = 0.0
                ev = assoc.evidence

        self._current_state = out_state
        if out_state in ("TEAM_A", "TEAM_B"):
            self._last_team_state = out_state

        self._state_counts[out_state] = self._state_counts.get(out_state, 0) + 1
        pf = PossessionFrame(
            frame=assoc.frame,
            timestamp_s=assoc.timestamp_s,
            possession_state=out_state,
            controlling_player_id=assoc.player_id if assoc.state == "CONTROLLED" else None,
            confidence=round(conf, 3),
            evidence=ev,
            association_state=assoc.state,
        )
        self.frames.append(pf)
        return pf

    def build_sequences(self) -> list[PossessionSequence]:
        """Extract contiguous Team A / Team B possession spells with durations & players."""
        seqs: list[PossessionSequence] = []
        if not self.frames:
            return seqs

        cur_state: str | None = None
        start_f = 0
        start_t = 0.0
        players_set: set[int] = set()
        confs: list[float] = []
        seq_idx = 0

        def _flush(end_f: int, end_t: float):
            nonlocal seq_idx
            if cur_state in ("TEAM_A", "TEAM_B"):
                seq_idx += 1
                dur = max(1.0 / self.fps, end_t - start_t + (1.0 / self.fps))
                seqs.append(
                    PossessionSequence(
                        sequence_id=seq_idx,
                        possession_state=cur_state,
                        start_frame=start_f,
                        end_frame=end_f,
                        start_time_s=round(start_f / self.fps, 3),
                        end_time_s=round(end_f / self.fps, 3),
                        duration_s=round(dur, 3),
                        primary_players=sorted(players_set),
                        avg_confidence=round(sum(confs) / len(confs), 3) if confs else 0.0,
                    )
                )

        prev_f = self.frames[0].frame
        prev_t = self.frames[0].timestamp_s
        for pf in self.frames:
            if pf.possession_state in ("TEAM_A", "TEAM_B"):
                if cur_state == pf.possession_state:
                    if pf.controlling_player_id is not None:
                        players_set.add(pf.controlling_player_id)
                    confs.append(pf.confidence)
                else:
                    _flush(prev_f, prev_t)
                    cur_state = pf.possession_state
                    start_f = pf.frame
                    start_t = pf.timestamp_s
                    players_set = {pf.controlling_player_id} if pf.controlling_player_id is not None else set()
                    confs = [pf.confidence]
            else:
                _flush(prev_f, prev_t)
                cur_state = None
                players_set = set()
                confs = []
            prev_f = pf.frame
            prev_t = pf.timestamp_s

        _flush(prev_f, prev_t)
        return seqs

    def get_summary(self) -> dict[str, Any]:
        """Compute interpretable percentages partitioning 100% of total observed frames."""
        tot = max(1, len(self.frames))
        dt = 1.0 / self.fps
        seqs = self.build_sequences()
        durs = [s.duration_s for s in seqs]
        pct = {k: round(100.0 * self._state_counts.get(k, 0) / tot, 1) for k in ("TEAM_A", "TEAM_B", "CONTESTED", "LOOSE", "UNKNOWN")}
        known_frames = self._state_counts.get("TEAM_A", 0) + self._state_counts.get("TEAM_B", 0)
        return {
            "total_frames": len(self.frames),
            "total_duration_s": round(len(self.frames) * dt, 2),
            "team_a_pct": pct["TEAM_A"],
            "team_b_pct": pct["TEAM_B"],
            "contested_pct": pct["CONTESTED"],
            "loose_pct": pct["LOOSE"],
            "unknown_pct": pct["UNKNOWN"],
            "team_a_duration_s": round(self._state_counts.get("TEAM_A", 0) * dt, 2),
            "team_b_duration_s": round(self._state_counts.get("TEAM_B", 0) * dt, 2),
            "contested_duration_s": round(self._state_counts.get("CONTESTED", 0) * dt, 2),
            "loose_duration_s": round(self._state_counts.get("LOOSE", 0) * dt, 2),
            "unknown_duration_s": round(self._state_counts.get("UNKNOWN", 0) * dt, 2),
            "known_team_share_a_pct": round(100.0 * self._state_counts.get("TEAM_A", 0) / known_frames, 1) if known_frames > 0 else None,
            "known_team_share_b_pct": round(100.0 * self._state_counts.get("TEAM_B", 0) / known_frames, 1) if known_frames > 0 else None,
            "sequence_count": len(seqs),
            "avg_sequence_duration_s": round(sum(durs) / len(durs), 2) if durs else 0.0,
            "longest_sequence_duration_s": round(max(durs), 2) if durs else 0.0,
        }
