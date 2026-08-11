"""The pipeline, in order.

Each stage reads artifacts and writes exactly one. `PIPELINE` is the order the
runner uses and the order the UI displays.
"""
from . import (s00_ingest, s01_relevance, s02_segment, s03_calibrate, s04_pose,
               s05_identify, s06_metrics, s07_profiles, s08_finance, s09_training)

PER_MATCH = [
    ("ingest", s00_ingest, "register the file"),
    ("relevance", s01_relevance, "keep only live play"),
    ("segment", s02_segment, "find players and ball, hold identity"),
    ("calibrate", s03_calibrate, "pixels to pitch metres"),
    ("pose", s04_pose, "skeletons where the movement matters"),
    ("identify", s05_identify, "team, number, name, portrait"),
    ("metrics", s06_metrics, "the measurements"),
]

GLOBAL = [
    ("profiles", s07_profiles, "one profile per person across matches"),
    ("finance", s08_finance, "value the book"),
    ("training", s09_training, "personalised regimes"),
]

__all__ = ["PER_MATCH", "GLOBAL", "s00_ingest", "s01_relevance", "s02_segment",
           "s03_calibrate", "s04_pose", "s05_identify", "s06_metrics",
           "s07_profiles", "s08_finance", "s09_training"]
