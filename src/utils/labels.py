"""Single source of truth for class names, display names and colours."""

from __future__ import annotations

ROLE_CLASSES = ["striker", "non_striker", "umpire", "wicketkeeper", "other"]
ROLE_DISPLAY = {
    "striker": "Striker",
    "non_striker": "Non-Striker",
    "umpire": "Umpire",
    "wicketkeeper": "Wicketkeeper",
    "other": "Other Person",
}
# BGR colours (OpenCV)
ROLE_COLORS = {
    "striker": (0, 140, 255),       # orange
    "non_striker": (0, 230, 255),   # yellow
    "umpire": (255, 0, 255),        # magenta
    "wicketkeeper": (255, 200, 0),  # cyan-blue
    "other": (170, 170, 170),       # grey
}

ACTIVITY_CLASSES = ["no_event", "normal", "wide", "leg_bye", "boundary"]
ACTIVITY_DISPLAY = {
    "no_event": "No Event",
    "normal": "Normal Delivery",
    "wide": "Wide",
    "leg_bye": "Leg Bye",
    "boundary": "Boundary",
}
ACTIVITY_COLORS = {
    "no_event": (90, 90, 90),
    "normal": (200, 200, 200),
    "wide": (200, 60, 160),     # purple
    "leg_bye": (255, 140, 30),  # blue
    "boundary": (60, 200, 60),  # green
}
# The three classes required by the assessment. Helper classes are mapped to "other_event" in the
# "target view" of the evaluation so that the required-class metrics are reported separately.
TARGET_ACTIVITIES = ["wide", "leg_bye", "boundary"]
HELPER_ACTIVITIES = ["no_event", "normal"]


def role_index(name: str) -> int:
    return ROLE_CLASSES.index(normalize_role(name))


def normalize_role(name: str) -> str:
    """Accept display names, CVAT labels and common variants."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "nonstriker": "non_striker",
        "non_striker": "non_striker",
        "keeper": "wicketkeeper",
        "wicket_keeper": "wicketkeeper",
        "wk": "wicketkeeper",
        "other_person": "other",
        "fielder": "other",
        "bowler": "other",
        "person": "other",
        "batter": "striker",
    }
    key = aliases.get(key, key)
    if key not in ROLE_CLASSES:
        raise ValueError(f"Unknown role label: {name!r}")
    return key


def normalize_activity(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "legbye": "leg_bye",
        "four": "boundary",
        "six": "boundary",
        "boundary_4": "boundary",
        "boundary_6": "boundary",
        "dot": "normal",
        "run": "normal",
        "normal_delivery": "normal",
        "none": "no_event",
        "background": "no_event",
        "between_deliveries": "no_event",
    }
    key = aliases.get(key, key)
    if key not in ACTIVITY_CLASSES:
        raise ValueError(f"Unknown activity label: {name!r}")
    return key
