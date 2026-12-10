"""Milestone 3 Orchestrator: runs Phases 2-8 tactical modules per frame and exports structured reports."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from event_models import (
    BallAssociation,
    BallObservation,
    FormationSnapshot,
    PassEvent,
    PossessionFrame,
    TeamShapeSnapshot,
)
from formation import FormationEstimator
from pass_detection import PassDetector, PassNetworkBuilder
from player_roles import PlayerRoleProfiler
from possession import BallPlayerAssociator, PossessionEstimator
from tactical_states import TacticalStateEstimator
from team_shape import TeamShapeAnalyzer


@dataclass
class TacticalFrameOutput:
    ball_obs: BallObservation
    association: BallAssociation
    possession: PossessionFrame
    shape_a: TeamShapeSnapshot
    shape_b: TeamShapeSnapshot
    centroid_distance_m: float | None
    formation_a: FormationSnapshot
    formation_b: FormationSnapshot
    tactical_state_a: str
    tactical_state_b: str
    pass_event: PassEvent | None


class TacticalIntelligenceEngine:
    """Lightweight per-frame coordinator combining Phases 2-8 without re-running heavy inference."""

    def __init__(self, fps: float = 30.0):
        self.fps = max(1.0, float(fps))
        self.associator = BallPlayerAssociator(fps=self.fps)
        self.possession = PossessionEstimator(fps=self.fps)
        self.pass_detector = PassDetector(fps=self.fps)
        self.team_shape = TeamShapeAnalyzer(min_players=4)
        self.formation = FormationEstimator(fps=self.fps, min_players=7)
        self.tactical_states = TacticalStateEstimator(fps=self.fps)
        self.role_profiler = PlayerRoleProfiler(fps=self.fps, min_observation_s=3.5)

        self._player_pos_acc: dict[int, list[tuple[float, float]]] = {}
        self.frame_records: list[dict[str, Any]] = []

    def step(
        self,
        frame_index: int,
        ball_state,
        players_data: list[dict[str, Any]],
        attack_dir_a: int,
        attack_dir_b: int,
        projection_allowed: bool,
    ) -> TacticalFrameOutput:
        t_s = round(frame_index / self.fps, 4)

        if ball_state is None:
            ball_obs = BallObservation(
                frame=frame_index, timestamp_s=t_s, image_xy=None, pitch_xy=None,
                is_real_detection=False, is_airborne=False, detector_source="none",
                tracking_status="LOST", consecutive_missing=99, confidence=0.0, pitch_confidence=0.0,
            )
        else:
            ball_obs = BallObservation(
                frame=frame_index,
                timestamp_s=t_s,
                image_xy=ball_state.image_pos,
                pitch_xy=ball_state.pitch_pos if projection_allowed else None,
                is_real_detection=bool(ball_state.is_real_detection),
                is_airborne=bool(ball_state.is_airborne),
                detector_source=getattr(ball_state, "detector_source", "ball_model" if ball_state.is_real_detection else "none"),
                tracking_status=getattr(ball_state, "tracking_status", "DETECTED" if ball_state.is_real_detection else "LOST"),
                consecutive_missing=int(getattr(ball_state, "consecutive_missing", 0)),
                confidence=float(ball_state.confidence),
                pitch_confidence=float(getattr(ball_state, "pitch_confidence", 0.0)) if projection_allowed else 0.0,
            )

        assoc = self.associator.update(ball_obs, players_data, projection_allowed=projection_allowed)
        poss_f = self.possession.update(assoc)
        pass_ev = self.pass_detector.update(ball_obs, assoc)
        shape_a, shape_b, cdist = self.team_shape.update(frame_index, t_s, players_data, projection_allowed=projection_allowed)
        form_a, form_b = self.formation.update(frame_index, t_s, players_data, attack_dir_a, attack_dir_b, projection_allowed=projection_allowed)
        tac_a, tac_b = self.tactical_states.update(
            frame_index, t_s, poss_f, ball_obs, shape_a, shape_b, attack_dir_a, attack_dir_b
        )

        # Accumulate reliable positions for pass network nodes
        if projection_allowed:
            for p in players_data:
                if p.get("label") == "player" and p.get("pitch_xy") is not None and float(p.get("pitch_confidence", 0.0)) >= 0.25:
                    tid = int(p["track_id"])
                    self._player_pos_acc.setdefault(tid, []).append((float(p["pitch_xy"][0]), float(p["pitch_xy"][1])))

        self.frame_records.append(
            {
                "frame": frame_index,
                "t_sec": t_s,
                "ball_status": ball_obs.tracking_status,
                "ball_source": ball_obs.detector_source,
                "association_state": assoc.state,
                "controlling_player_id": assoc.player_id,
                "possession": poss_f.possession_state,
                "possession_conf": poss_f.confidence,
                "tactical_state_a": tac_a,
                "tactical_state_b": tac_b,
                "formation_a": form_a.formation_label,
                "formation_a_conf": form_a.confidence,
                "formation_b": form_b.formation_label,
                "formation_b_conf": form_b.confidence,
                "shape_a": {
                    "n": shape_a.valid_player_count,
                    "centroid": shape_a.centroid_xy_m,
                    "width_m": shape_a.width_m,
                    "length_m": shape_a.length_m,
                    "hull_area_m2": shape_a.convex_hull_area_m2,
                    "hull": shape_a.hull_vertices_m,
                } if shape_a.valid else None,
                "shape_b": {
                    "n": shape_b.valid_player_count,
                    "centroid": shape_b.centroid_xy_m,
                    "width_m": shape_b.width_m,
                    "length_m": shape_b.length_m,
                    "hull_area_m2": shape_b.convex_hull_area_m2,
                    "hull": shape_b.hull_vertices_m,
                } if shape_b.valid else None,
                "inter_team_centroid_dist_m": cdist,
            }
        )

        return TacticalFrameOutput(
            ball_obs=ball_obs,
            association=assoc,
            possession=poss_f,
            shape_a=shape_a,
            shape_b=shape_b,
            centroid_distance_m=cdist,
            formation_a=form_a,
            formation_b=form_b,
            tactical_state_a=tac_a,
            tactical_state_b=tac_b,
            pass_event=pass_ev,
        )

    def finalize_summary(
        self,
        telemetry_frames: list[dict[str, Any]],
        player_roles: dict[int, str],
        player_teams: dict[int, int],
        attack_dir_a: int,
        attack_dir_b: int,
    ) -> dict[str, Any]:
        """Compute full match tactical intelligence summaries, pass network, and player role profiles."""
        mean_pos = {
            tid: (float(np.mean([x[0] for x in pts])), float(np.mean([x[1] for x in pts])))
            for tid, pts in self._player_pos_acc.items()
            if pts
        }
        poss_sum = self.possession.get_summary()
        poss_seqs = [s.to_dict() for s in self.possession.build_sequences()]
        pass_events = [e.to_dict() for e in self.pass_detector.events]
        pass_net = PassNetworkBuilder.build(
            self.pass_detector.events,
            mean_pos,
            player_teams,
            min_confidence=0.45,
        )
        shape_sum = self.team_shape.get_summary()
        form_tl = self.formation.build_timeline()
        tac_segs = [s.to_dict() for s in self.tactical_states.build_segments()]
        profiles = [
            p.to_dict()
            for p in self.role_profiler.profile_players(
                telemetry_frames, player_roles, player_teams, attack_dir_a, attack_dir_b
            )
        ]

        return {
            "possession_summary": poss_sum,
            "possession_sequences": poss_seqs,
            "pass_events": pass_events,
            "pass_network": pass_net,
            "team_shape_summary": shape_sum,
            "formation_timeline": form_tl,
            "tactical_state_segments": tac_segs,
            "player_role_profiles": profiles,
        }

    def export_milestone3_files(
        self,
        out_dir: Path,
        video_stem: str,
        summary_bundle: dict[str, Any],
    ):
        """Export Phase 10 CSV and JSON deliverables cleanly to outputs/milestone3/ (per-video & canonical)."""
        out_dir.mkdir(parents=True, exist_ok=True)

        def _write_csv(name: str, rows: list[dict[str, Any]], default_cols: list[str]):
            for fn in (f"{video_stem}_{name}", name):
                p = out_dir / fn
                cols = list(rows[0].keys()) if rows else default_cols
                with open(p, "w", newline="", encoding="utf-8") as fp:
                    w = csv.DictWriter(fp, fieldnames=cols)
                    w.writeheader()
                    if rows:
                        w.writerows(rows)

        # 1. Possession summary CSV & Possession timeline CSV
        poss_row = {"video": video_stem, **summary_bundle["possession_summary"]}
        _write_csv("possession_summary.csv", [poss_row], list(poss_row.keys()))

        poss_tl_rows = [
            {
                "frame": pf.frame,
                "timestamp_s": pf.timestamp_s,
                "possession_state": pf.possession_state,
                "controlling_player_id": pf.controlling_player_id,
                "association_state": pf.association_state,
                "confidence": pf.confidence,
                "evidence": pf.evidence,
            }
            for pf in self.possession.frames
        ]
        _write_csv(
            "possession_timeline.csv",
            poss_tl_rows,
            ["frame", "timestamp_s", "possession_state", "controlling_player_id", "association_state", "confidence", "evidence"],
        )

        # 2. Pass events CSV
        pass_cols = [
            "event_id", "frame", "timestamp_s", "start_frame", "end_frame", "start_time_s", "end_time_s",
            "passer_id", "receiver_id", "team_id", "receiver_team_id", "team",
            "start_pitch_xy", "end_pitch_xy", "distance_m", "duration_s",
            "ball_coverage_ratio", "confidence", "classification", "evidence", "valid",
        ]
        _write_csv("pass_events.csv", summary_bundle["pass_events"], pass_cols)

        # 3. Team shape timeline CSV
        shape_rows = []
        for sa, sb, ( _, cdist) in zip(self.team_shape.snapshots_a, self.team_shape.snapshots_b, self.team_shape.centroid_distances_m):
            shape_rows.append(
                {
                    "frame": sa.frame,
                    "timestamp_s": sa.timestamp_s,
                    "team_a_players": sa.valid_player_count,
                    "team_a_centroid_x_m": sa.centroid_xy_m[0] if sa.centroid_xy_m else "",
                    "team_a_centroid_y_m": sa.centroid_xy_m[1] if sa.centroid_xy_m else "",
                    "team_a_width_m": sa.width_m if sa.width_m is not None else "",
                    "team_a_length_m": sa.length_m if sa.length_m is not None else "",
                    "team_a_hull_area_m2": sa.convex_hull_area_m2 if sa.convex_hull_area_m2 is not None else "",
                    "team_a_mean_centroid_dist_m": sa.mean_dist_to_centroid_m if sa.mean_dist_to_centroid_m is not None else "",
                    "team_b_players": sb.valid_player_count,
                    "team_b_centroid_x_m": sb.centroid_xy_m[0] if sb.centroid_xy_m else "",
                    "team_b_centroid_y_m": sb.centroid_xy_m[1] if sb.centroid_xy_m else "",
                    "team_b_width_m": sb.width_m if sb.width_m is not None else "",
                    "team_b_length_m": sb.length_m if sb.length_m is not None else "",
                    "team_b_hull_area_m2": sb.convex_hull_area_m2 if sb.convex_hull_area_m2 is not None else "",
                    "team_b_mean_centroid_dist_m": sb.mean_dist_to_centroid_m if sb.mean_dist_to_centroid_m is not None else "",
                    "inter_team_centroid_dist_m": cdist if cdist is not None else "",
                }
            )
        _write_csv("team_shape_timeline.csv", shape_rows, ["frame", "timestamp_s"])

        # 4. Tactical states CSV
        tac_cols = ["event_id", "team_id", "team", "state", "start_frame", "end_frame", "start_time_s", "end_time_s", "duration_s", "confidence", "evidence"]
        _write_csv("tactical_states.csv", summary_bundle["tactical_state_segments"], tac_cols)

        # 5. Formation timeline JSON
        for fn in (f"{video_stem}_formation_timeline.json", "formation_timeline.json"):
            with open(out_dir / fn, "w", encoding="utf-8") as fp:
                json.dump(
                    {
                        "video": video_stem,
                        "timeline": summary_bundle["formation_timeline"],
                        "pass_network": summary_bundle["pass_network"],
                    },
                    fp,
                    indent=2,
                )

        # 6. Player role profiles CSV
        prof_cols = ["track_id", "team", "detected_role", "likely_profile", "confidence", "observation_frames", "observation_s", "mean_pitch_xy", "evidence"]
        _write_csv("player_role_profiles.csv", summary_bundle["player_role_profiles"], prof_cols)
