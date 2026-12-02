"""Placing things: an occupancy registry, point sampling, dart throwing, settling, walkability."""

from . import sample, walk
from .occupancy import Occupancy
from .sample import by_density, pick, poisson_disk, settle, spaced, throw, uniform, weighted
from .walk import WalkGrid, astar, chamfer_distance, flood

__all__ = [
    "sample",
    "walk",
    "Occupancy",
    "by_density",
    "pick",
    "poisson_disk",
    "settle",
    "spaced",
    "throw",
    "uniform",
    "weighted",
    "WalkGrid",
    "astar",
    "chamfer_distance",
    "flood",
]
