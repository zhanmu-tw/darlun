"""Flow-match sampler (DESIGN.md §4.4)."""

from qi.engine.models.sampler.flow_match_euler import (
    FlowMatchEulerSchedule,
    calculate_shift,
)

__all__ = ["FlowMatchEulerSchedule", "calculate_shift"]