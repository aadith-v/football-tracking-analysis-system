"""Phase 8: Explainable Player Role Profiling (Cautious on Short Highlights)."""

from typing import Any
import numpy as np

from event_models import PlayerRoleProfile


class PlayerRoleProfiler:
    """Infers tactical roles from observed pitch distributions relative to team shape & attack direction.

    Requires sufficient observation duration (>= min_observation_s) AND known attacking direction
    for directional outfield roles; otherwise returns 'Unknown' cleanly without guessing.
    """

    def __init__(self, fps: float = 30.0, min_observation_s: float = 3.5):
        self.fps = max(1.0, float(fps))
        self.min_observation_s = float(min_observation_s)

    def profile_players(
        self,
        telemetry_frames: list[dict[str, Any]],
        player_roles: dict[int, str],
        player_teams: dict[int, int],
        attack_dir_a: int,
        attack_dir_b: int,
    ) -> list[PlayerRoleProfile]:
        """Compute explainable player role profiles from observed match trajectories."""
        by_id: dict[int, list[tuple[float, float]]] = {}
        for fr in telemetry_frames:
            for p in fr.get("players", []):
                pxy = p.get("pitch_xy")
                if pxy is None:
                    continue
                if float(p.get("pitch_conf", 0.8)) < 0.25:
                    continue
                by_id.setdefault(int(p["id"]), []).append((float(pxy[0]), float(pxy[1])))

        # Compute per-team depth span across players with valid observations
        team_depths: dict[int, list[float]] = {0: [], 1: []}
        for tid, pts in by_id.items():
            if player_roles.get(tid, "player") != "player":
                continue
            tm = player_teams.get(tid)
            if tm not in (0, 1):
                continue
            adir = attack_dir_a if tm == 0 else attack_dir_b
            if adir == 0:
                continue
            mx = float(np.mean([p[0] for p in pts]))
            team_depths[tm].append(mx if adir == 1 else (105.0 - mx))

        profiles: list[PlayerRoleProfile] = []
        for tid in sorted(by_id.keys()):
            pts = by_id[tid]
            n_frames = len(pts)
            obs_s = n_frames / self.fps
            role = player_roles.get(tid, "player")
            team_id = player_teams.get(tid) if role == "player" else None
            team_label = "Team A" if team_id == 0 else ("Team B" if team_id == 1 else role.upper())

            mx = float(np.mean([p[0] for p in pts]))
            my = float(np.mean([p[1] for p in pts]))
            mean_xy = (round(mx, 2), round(my, 2))

            if role == "goalkeeper":
                profiles.append(
                    PlayerRoleProfile(
                        track_id=tid, team=team_label, detected_role=role,
                        likely_profile="Goalkeeper", confidence=0.88 if obs_s >= 1.5 else 0.55,
                        observation_frames=n_frames, observation_s=round(obs_s, 2),
                        mean_pitch_xy=mean_xy, evidence=f"gk_class, pos=({mx:.1f},{my:.1f})m",
                    )
                )
                continue

            if role in ("referee", "unknown"):
                continue

            if obs_s < self.min_observation_s:
                profiles.append(
                    PlayerRoleProfile(
                        track_id=tid, team=team_label, detected_role=role,
                        likely_profile="Unknown", confidence=0.0,
                        observation_frames=n_frames, observation_s=round(obs_s, 2),
                        mean_pitch_xy=mean_xy,
                        evidence=f"insufficient_duration({obs_s:.1f}s<{self.min_observation_s:.1f}s)",
                    )
                )
                continue

            adir = attack_dir_a if team_id == 0 else (attack_dir_b if team_id == 1 else 0)
            if adir == 0 or team_id not in (0, 1) or len(team_depths[team_id]) < 4:
                profiles.append(
                    PlayerRoleProfile(
                        track_id=tid, team=team_label, detected_role=role,
                        likely_profile="Unknown", confidence=0.0,
                        observation_frames=n_frames, observation_s=round(obs_s, 2),
                        mean_pitch_xy=mean_xy,
                        evidence="insufficient_team_direction_or_context",
                    )
                )
                continue

            t_vals = team_depths[team_id]
            d_min, d_max = min(t_vals), max(t_vals)
            d_span = max(10.0, d_max - d_min)
            my_depth = mx if adir == 1 else (105.0 - mx)
            rel_depth = max(0.0, min(1.0, (my_depth - d_min) / d_span))

            lat_offset = abs(my - 34.0)  # 0 = center axis, 34 = touchline
            wide_band = lat_offset >= 16.5

            if rel_depth <= 0.30:
                likely = "Fullback" if wide_band else "Central Defender"
            elif rel_depth <= 0.48:
                likely = "Fullback" if lat_offset >= 19.0 else "Defensive Midfielder"
            elif rel_depth <= 0.68:
                likely = "Winger" if wide_band else "Central Midfielder"
            elif rel_depth <= 0.84:
                likely = "Winger" if wide_band else "Attacking Midfielder"
            else:
                likely = "Winger" if lat_offset >= 18.0 else "Striker"

            dur_factor = min(1.0, obs_s / 15.0)  # Short 4-7s clips capped proportionally (<0.65)
            conf = round(min(0.90, 0.30 + 0.45 * dur_factor + 0.15 * min(1.0, len(t_vals) / 10.0)), 3)
            profiles.append(
                PlayerRoleProfile(
                    track_id=tid,
                    team=team_label,
                    detected_role=role,
                    likely_profile=likely,
                    confidence=conf,
                    observation_frames=n_frames,
                    observation_s=round(obs_s, 2),
                    mean_pitch_xy=mean_xy,
                    evidence=f"rel_depth={rel_depth:.2f}, lat_off={lat_offset:.1f}m, dur={obs_s:.1f}s",
                )
            )
        return profiles
