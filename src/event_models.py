"""Shared typed data schemas for Milestone 3 tactical intelligence modules.

All pitch coordinates are explicitly in meters (105.0m x 68.0m FIFA field) and speeds in m/s or km/h.
Image-space coordinates (px) are explicitly named and never mixed with metric pitch coordinates.
"""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BallObservation:
    frame: int
    timestamp_s: float
    image_xy: tuple[int, int] | None
    pitch_xy: tuple[float, float] | None
    is_real_detection: bool
    is_airborne: bool
    detector_source: str  # "ball_model", "player_model", "consensus", "predicted", "none"
    tracking_status: str  # "DETECTED", "PREDICTED", "LOST"
    consecutive_missing: int
    confidence: float
    pitch_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BallAssociation:
    frame: int
    timestamp_s: float
    state: str  # "CONTROLLED", "CONTESTED", "LOOSE", "UNKNOWN"
    player_id: int | None
    team_id: int | None  # 0 = Team A, 1 = Team B, None = unassigned/unknown
    distance: float | None  # distance in meters (pitch) or px (image fallback)
    dist_unit: str  # "m", "px", "none"
    confidence: float
    runner_up_id: int | None = None
    runner_up_dist: float | None = None
    evidence: str = ""
    valid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PossessionFrame:
    frame: int
    timestamp_s: float
    possession_state: str  # "TEAM_A", "TEAM_B", "CONTESTED", "LOOSE", "UNKNOWN"
    controlling_player_id: int | None
    confidence: float
    evidence: str
    association_state: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PossessionSequence:
    sequence_id: int
    possession_state: str  # "TEAM_A" or "TEAM_B"
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    primary_players: list[int] = field(default_factory=list)
    avg_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PassEvent:
    event_id: str
    frame: int
    timestamp_s: float
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    passer_id: int | None
    receiver_id: int | None
    team_id: int | None
    receiver_team_id: int | None
    start_pitch_xy: tuple[float, float] | None
    end_pitch_xy: tuple[float, float] | None
    distance_m: float | None
    duration_s: float
    ball_coverage_ratio: float
    confidence: float
    classification: str  # COMPLETED_PASS, INTERCEPTED_PASS, INCOMPLETE_PASS, POTENTIAL_PASS, UNKNOWN
    evidence: str
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["team"] = "Team A" if self.team_id == 0 else ("Team B" if self.team_id == 1 else "UNKNOWN")
        return d


@dataclass
class TeamShapeSnapshot:
    frame: int
    timestamp_s: float
    team_id: int
    valid_player_count: int
    centroid_xy_m: tuple[float, float] | None
    width_m: float | None
    length_m: float | None
    convex_hull_area_m2: float | None
    mean_dist_to_centroid_m: float | None
    mean_nn_dist_m: float | None
    hull_vertices_m: list[tuple[float, float]] = field(default_factory=list)
    confidence: float = 0.0
    valid: bool = False
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["team"] = "Team A" if self.team_id == 0 else "Team B"
        return d


@dataclass
class FormationSnapshot:
    frame: int
    timestamp_s: float
    team_id: int
    formation_label: str  # e.g. "4-3-3", "4-4-2", ..., or "UNKNOWN"
    confidence: float
    valid_player_count: int
    line_counts: list[int] = field(default_factory=list)
    line_depths_m: list[float] = field(default_factory=list)
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["team"] = "Team A" if self.team_id == 0 else "Team B"
        return d


@dataclass
class TacticalStateSegment:
    event_id: str
    team_id: int
    state: str  # ATTACKING, DEFENDING, ATTACKING_TRANSITION, DEFENSIVE_TRANSITION, SET_PIECE_OR_RESTART, UNKNOWN
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    confidence: float
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["team"] = "Team A" if self.team_id == 0 else "Team B"
        return d


@dataclass
class PlayerRoleProfile:
    track_id: int
    team: str
    detected_role: str
    likely_profile: str  # Central Defender, Fullback, Defensive Midfielder, ..., Goalkeeper, UNKNOWN
    confidence: float
    observation_frames: int
    observation_s: float
    mean_pitch_xy: tuple[float, float] | None
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
