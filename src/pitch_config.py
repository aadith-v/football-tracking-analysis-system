"""FIFA standard 105.0m x 68.0m pitch keypoint coordinates for the 32-keypoint pose model."""

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

PITCH_POINTS = {
    # Left touchline / goal line (x = 0.0)
    0: (0.0, 0.0),
    1: (0.0, 13.84),
    2: (0.0, 24.84),
    3: (0.0, 43.16),
    4: (0.0, 54.16),
    5: (0.0, 68.0),

    # Left goal area (x = 5.5) & left penalty spot (x = 11.0)
    6: (5.5, 24.84),
    7: (5.5, 43.16),
    8: (11.0, 34.0),

    # Left penalty area edge & arc intersections (x = 16.5)
    9: (16.5, 13.84),
    10: (16.5, 26.69),
    11: (16.5, 41.31),
    12: (16.5, 54.16),

    # Halfway line (x = 52.5)
    13: (52.5, 0.0),
    14: (52.5, 24.85),
    15: (52.5, 43.15),
    16: (52.5, 68.0),

    # Right penalty area edge & arc intersections (x = 88.5)
    17: (88.5, 13.84),
    18: (88.5, 26.69),
    19: (88.5, 41.31),
    20: (88.5, 54.16),

    # Right penalty spot (x = 94.0) & right goal area (x = 99.5)
    21: (94.0, 34.0),
    22: (99.5, 24.84),
    23: (99.5, 43.16),

    # Right touchline / goal line (x = 105.0)
    24: (105.0, 0.0),
    25: (105.0, 13.84),
    26: (105.0, 24.84),
    27: (105.0, 43.16),
    28: (105.0, 54.16),
    29: (105.0, 68.0),

    # Center circle horizontal extremities (y = 34.0, radius = 9.15)
    30: (43.35, 34.0),
    31: (61.65, 34.0),
}
