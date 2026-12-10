"""Phase 5: Outfield Team Shape and Compactness Spatial Intelligence."""

import math
from typing import Any
import cv2
import numpy as np

from event_models import TeamShapeSnapshot


class TeamShapeAnalyzer:
    """Calculates outfield team centroid, width, length, convex hull area, and nearest-neighbor spread.

    Strictly excludes goalkeepers, referees, unknown roles, and low-confidence pitch projections.
    """

    def __init__(self, min_players: int = 4, min_pitch_conf: float = 0.25):
        self.min_players = max(3, int(min_players))
        self.min_pitch_conf = float(min_pitch_conf)
        self.snapshots_a: list[TeamShapeSnapshot] = []
        self.snapshots_b: list[TeamShapeSnapshot] = []
        self.centroid_distances_m: list[tuple[int, float | None]] = []

    def _compute_team(
        self,
        frame: int,
        timestamp_s: float,
        team_id: int,
        players: list[dict[str, Any]],
        projection_allowed: bool,
    ) -> TeamShapeSnapshot:
        if not projection_allowed:
            return TeamShapeSnapshot(
                frame=frame,
                timestamp_s=timestamp_s,
                team_id=team_id,
                valid_player_count=0,
                centroid_xy_m=None,
                width_m=None,
                length_m=None,
                convex_hull_area_m2=None,
                mean_dist_to_centroid_m=None,
                mean_nn_dist_m=None,
                confidence=0.0,
                valid=False,
                evidence="projection_disabled_by_scene_gate",
            )

        pts: list[tuple[float, float]] = []
        confs: list[float] = []
        for p in players:
            role = p.get("role", p.get("label", "player"))
            if role != "player":
                continue
            if p.get("team") != team_id:
                continue
            pxy = p.get("pitch_xy")
            if pxy is None:
                continue
            p_conf = float(p.get("pitch_conf", p.get("pitch_confidence", 0.8)))
            if p_conf < self.min_pitch_conf:
                continue
            px, py = float(pxy[0]), float(pxy[1])
            if 0.0 <= px <= 105.0 and 0.0 <= py <= 68.0:
                pts.append((px, py))
                confs.append(p_conf)

        n = len(pts)
        if n < self.min_players:
            return TeamShapeSnapshot(
                frame=frame,
                timestamp_s=timestamp_s,
                team_id=team_id,
                valid_player_count=n,
                centroid_xy_m=None,
                width_m=None,
                length_m=None,
                convex_hull_area_m2=None,
                mean_dist_to_centroid_m=None,
                mean_nn_dist_m=None,
                confidence=0.0,
                valid=False,
                evidence=f"insufficient_outfield_players({n}<{self.min_players})",
            )

        arr = np.asarray(pts, dtype=np.float32)
        cx, cy = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
        length_m = float(np.max(arr[:, 0]) - np.min(arr[:, 0]))
        width_m = float(np.max(arr[:, 1]) - np.min(arr[:, 1]))

        # Convex hull area (m^2)
        hull = cv2.convexHull(arr)
        hull_area = float(cv2.contourArea(hull))
        hull_verts = [(round(float(v[0][0]), 2), round(float(v[0][1]), 2)) for v in hull]

        # Mean Euclidean distance to team centroid (m)
        dists_to_c = np.linalg.norm(arr - np.array([cx, cy], dtype=np.float32), axis=1)
        mean_c_dist = float(np.mean(dists_to_c))

        # Mean nearest-neighbor teammate distance (m)
        diff = arr[:, None, :] - arr[None, :, :]
        pair_dists = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(pair_dists, np.inf)
        mean_nn = float(np.mean(np.min(pair_dists, axis=1)))

        mean_pconf = sum(confs) / len(confs)
        player_cov_factor = min(1.0, n / 9.0)
        conf = round(min(0.98, 0.35 + 0.40 * player_cov_factor + 0.25 * mean_pconf), 3)

        return TeamShapeSnapshot(
            frame=frame,
            timestamp_s=timestamp_s,
            team_id=team_id,
            valid_player_count=n,
            centroid_xy_m=(round(cx, 2), round(cy, 2)),
            width_m=round(width_m, 2),
            length_m=round(length_m, 2),
            convex_hull_area_m2=round(hull_area, 2),
            mean_dist_to_centroid_m=round(mean_c_dist, 2),
            mean_nn_dist_m=round(mean_nn, 2),
            hull_vertices_m=hull_verts,
            confidence=conf,
            valid=True,
            evidence=f"n={n}, hull={hull_area:.0f}m2, W={width_m:.1f}m, L={length_m:.1f}m",
        )

    def update(
        self,
        frame: int,
        timestamp_s: float,
        players: list[dict[str, Any]],
        projection_allowed: bool = True,
    ) -> tuple[TeamShapeSnapshot, TeamShapeSnapshot, float | None]:
        """Compute both Team A and Team B shape snapshots plus inter-team centroid distance."""
        sa = self._compute_team(frame, timestamp_s, 0, players, projection_allowed)
        sb = self._compute_team(frame, timestamp_s, 1, players, projection_allowed)
        self.snapshots_a.append(sa)
        self.snapshots_b.append(sb)

        cdist = None
        if sa.valid and sb.valid and sa.centroid_xy_m and sb.centroid_xy_m:
            cdist = round(
                math.hypot(
                    sa.centroid_xy_m[0] - sb.centroid_xy_m[0],
                    sa.centroid_xy_m[1] - sb.centroid_xy_m[1],
                ),
                2,
            )
        self.centroid_distances_m.append((frame, cdist))
        return sa, sb, cdist

    def get_summary(self) -> dict[str, Any]:
        """Summarize average Team A / Team B compactness and shape metrics across valid frames."""
        def _team_agg(snaps: list[TeamShapeSnapshot]):
            valid = [s for s in snaps if s.valid]
            if not valid:
                return {"valid_frames": 0, "avg_width_m": None, "avg_length_m": None, "avg_hull_area_m2": None, "avg_centroid_dist_m": None, "avg_nn_dist_m": None, "avg_players_visible": 0.0}
            return {
                "valid_frames": len(valid),
                "avg_width_m": round(sum(s.width_m for s in valid) / len(valid), 2),
                "avg_length_m": round(sum(s.length_m for s in valid) / len(valid), 2),
                "avg_hull_area_m2": round(sum(s.convex_hull_area_m2 for s in valid) / len(valid), 2),
                "avg_centroid_dist_m": round(sum(s.mean_dist_to_centroid_m for s in valid) / len(valid), 2),
                "avg_nn_dist_m": round(sum(s.mean_nn_dist_m for s in valid) / len(valid), 2),
                "avg_players_visible": round(sum(s.valid_player_count for s in valid) / len(valid), 1),
            }

        cdists = [d for _, d in self.centroid_distances_m if d is not None]
        return {
            "team_a": _team_agg(self.snapshots_a),
            "team_b": _team_agg(self.snapshots_b),
            "avg_inter_team_centroid_dist_m": round(sum(cdists) / len(cdists), 2) if cdists else None,
        }
