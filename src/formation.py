"""Phase 6: Explainable Outfield Formation Estimator with Uncertainty & Temporal Smoothing."""

from collections import Counter, deque
from typing import Any
import numpy as np
from sklearn.cluster import KMeans

from event_models import FormationSnapshot


FORMATION_TEMPLATES: dict[str, tuple[int, ...]] = {
    "4-3-3": (4, 3, 3),
    "4-4-2": (4, 4, 2),
    "3-5-2": (3, 5, 2),
    "3-4-3": (3, 4, 3),
    "4-2-3-1": (4, 2, 3, 1),
    "4-1-4-1": (4, 1, 4, 1),
}


class FormationEstimator:
    """Clusters reliable outfield player depths into tactical lines and scores canonical formations.

    Returns UNKNOWN cleanly when fewer than min_players (default 7) are reliably projected,
    when attacking orientation is unknown, or when cluster structure confidence is below min_confidence.
    """

    def __init__(
        self,
        fps: float = 30.0,
        min_players: int = 7,
        min_confidence: float = 0.52,
        smooth_window_s: float = 1.5,
    ):
        self.fps = max(1.0, float(fps))
        self.min_players = max(7, int(min_players))
        self.min_confidence = float(min_confidence)
        win_len = max(5, int(round(self.fps * smooth_window_s)))
        self._label_history: dict[int, deque[str]] = {0: deque(maxlen=win_len), 1: deque(maxlen=win_len)}
        self.snapshots: dict[int, list[FormationSnapshot]] = {0: [], 1: []}

    def _cluster_lines(self, depths: np.ndarray, k: int) -> tuple[list[int], list[float], float]:
        """Group 1D depth coordinates into k sorted lines (defense -> attack) and return separation score."""
        uniq = np.unique(np.round(depths, 1))
        if len(uniq) < k or len(depths) < k:
            return [], [], 0.0
        km = KMeans(n_clusters=k, random_state=0, n_init=4, max_iter=60)
        labels = km.fit_predict(depths.reshape(-1, 1))
        centers = km.cluster_centers_.ravel()
        order = np.argsort(centers)
        counts = [int(np.sum(labels == c_idx)) for c_idx in order]
        sorted_centers = [round(float(centers[c_idx]), 2) for c_idx in order]
        gaps = [sorted_centers[i + 1] - sorted_centers[i] for i in range(len(sorted_centers) - 1)]
        min_gap = min(gaps) if gaps else 0.0
        # Penalize degenerate lines (<1 player) or compressed <3m adjacent line gaps
        if min(counts) < 1 or min_gap < 2.8:
            return counts, sorted_centers, 0.0
        # Silhouette-like compactness proxy: ratio of mean inter-line gap to total team depth
        span = max(1.0, float(np.max(depths) - np.min(depths)))
        clarity = min(1.0, min_gap / max(4.0, span * (0.14 if k == 4 else 0.18)))
        return counts, sorted_centers, clarity

    def _estimate_team(
        self,
        frame: int,
        timestamp_s: float,
        team_id: int,
        players: list[dict[str, Any]],
        attack_dir: int,
        projection_allowed: bool,
    ) -> FormationSnapshot:
        if not projection_allowed:
            return FormationSnapshot(
                frame=frame, timestamp_s=timestamp_s, team_id=team_id,
                formation_label="UNKNOWN", confidence=0.0, valid_player_count=0,
                evidence="scene_projection_disabled",
            )

        outfield_xs = [
            float(p["pitch_xy"][0])
            for p in players
            if p.get("role", p.get("label", "player")) == "player"
            and p.get("team") == team_id
            and p.get("pitch_xy") is not None
            and float(p.get("pitch_conf", p.get("pitch_confidence", 0.8))) >= 0.25
        ]
        n = len(outfield_xs)
        if n < self.min_players:
            return FormationSnapshot(
                frame=frame, timestamp_s=timestamp_s, team_id=team_id,
                formation_label="UNKNOWN", confidence=0.0, valid_player_count=n,
                evidence=f"insufficient_outfielders({n}<{self.min_players})",
            )

        if attack_dir == 0:
            return FormationSnapshot(
                frame=frame, timestamp_s=timestamp_s, team_id=team_id,
                formation_label="UNKNOWN", confidence=0.0, valid_player_count=n,
                evidence=f"attack_direction_unknown(n={n})",
            )

        # Orient depths so smaller depth = defensive line, larger depth = attacking line
        depths = np.array([x if attack_dir == 1 else (105.0 - x) for x in outfield_xs], dtype=np.float32)

        counts3, c3, clarity3 = self._cluster_lines(depths, 3)
        counts4, c4, clarity4 = self._cluster_lines(depths, 4)

        best_name = "UNKNOWN"
        best_score = 0.0
        best_counts: list[int] = counts3 or counts4
        best_depths: list[float] = c3 or c4

        scale_factor = 10.0 / float(n)
        for fname, tmpl in FORMATION_TEMPLATES.items():
            k = len(tmpl)
            c_obs = counts3 if k == 3 else counts4
            d_obs = c3 if k == 3 else c4
            clar = clarity3 if k == 3 else clarity4
            if not c_obs or clar <= 0.0:
                continue
            # Scale observed partial team (7..10 outfielders) proportionally or match residual seats
            scaled_obs = [c * scale_factor for c in c_obs]
            l1_err = sum(abs(a - b) for a, b in zip(scaled_obs, tmpl))
            match_score = max(0.0, 1.0 - (l1_err / 4.5)) * (0.55 + 0.45 * clar) * min(1.0, n / 9.5)
            if match_score > best_score:
                best_score = match_score
                best_name = fname
                best_counts = c_obs
                best_depths = d_obs

        raw_label = best_name if best_score >= self.min_confidence else "UNKNOWN"
        hist = self._label_history[team_id]
        hist.append(raw_label)
        top_lbl, top_freq = Counter(hist).most_common(1)[0]
        final_label = top_lbl if (top_lbl != "UNKNOWN" and top_freq >= max(2, len(hist) // 2)) else raw_label

        return FormationSnapshot(
            frame=frame,
            timestamp_s=timestamp_s,
            team_id=team_id,
            formation_label=final_label,
            confidence=round(best_score, 3),
            valid_player_count=n,
            line_counts=best_counts,
            line_depths_m=best_depths,
            evidence=f"lines={best_counts}, n={n}, raw={best_name}({best_score:.2f})",
        )

    def update(
        self,
        frame: int,
        timestamp_s: float,
        players: list[dict[str, Any]],
        attack_dir_a: int,
        attack_dir_b: int,
        projection_allowed: bool = True,
    ) -> tuple[FormationSnapshot, FormationSnapshot]:
        fa = self._estimate_team(frame, timestamp_s, 0, players, attack_dir_a, projection_allowed)
        fb = self._estimate_team(frame, timestamp_s, 1, players, attack_dir_b, projection_allowed)
        self.snapshots[0].append(fa)
        self.snapshots[1].append(fb)
        return fa, fb

    def build_timeline(self) -> list[dict[str, Any]]:
        """Compress frame formations into contiguous temporal segments."""
        timeline: list[dict[str, Any]] = []
        for tid in (0, 1):
            snaps = self.snapshots[tid]
            if not snaps:
                continue
            cur = snaps[0]
            start_s = cur
            confs = [cur.confidence]
            counts = [cur.valid_player_count]
            for s in snaps[1:]:
                if s.formation_label == cur.formation_label:
                    confs.append(s.confidence)
                    counts.append(s.valid_player_count)
                    cur = s
                else:
                    timeline.append(
                        {
                            "team_id": tid,
                            "team": "Team A" if tid == 0 else "Team B",
                            "formation": cur.formation_label,
                            "confidence": round(sum(confs) / len(confs), 3),
                            "avg_valid_players": round(sum(counts) / len(counts), 1),
                            "start_frame": start_s.frame,
                            "end_frame": cur.frame,
                            "start_time_s": round(start_s.timestamp_s, 2),
                            "end_time_s": round(cur.timestamp_s, 2),
                            "evidence": cur.evidence,
                        }
                    )
                    cur = s
                    start_s = s
                    confs = [s.confidence]
                    counts = [s.valid_player_count]
            timeline.append(
                {
                    "team_id": tid,
                    "team": "Team A" if tid == 0 else "Team B",
                    "formation": cur.formation_label,
                    "confidence": round(sum(confs) / len(confs), 3),
                    "avg_valid_players": round(sum(counts) / len(counts), 1),
                    "start_frame": start_s.frame,
                    "end_frame": cur.frame,
                    "start_time_s": round(start_s.timestamp_s, 2),
                    "end_time_s": round(cur.timestamp_s, 2),
                    "evidence": cur.evidence,
                }
            )
        return timeline
