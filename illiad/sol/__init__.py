"""Scrape-off-layer tracing and geometry helpers."""

from . import stitching
from .crossings import (
    CrossingChunk,
    PlaneShardWriter,
    PlaneCrossingSource,
    ShardedPlaneCrossingSource,
)
from .tracer import (
    build_sol_magnetic_field,
    build_torch_magnetic_field,
    load_lcfs_boundary,
    minimum_boundary_distance,
    resolve_device,
)

__all__ = [
    "CrossingChunk",
    "PlaneShardWriter",
    "PlaneCrossingSource",
    "ShardedPlaneCrossingSource",
    "stitching",
    "build_sol_magnetic_field",
    "build_torch_magnetic_field",
    "load_lcfs_boundary",
    "minimum_boundary_distance",
    "resolve_device",
]
