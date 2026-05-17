from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from gaosu.config import CountConfig, Point
from gaosu.geometry import crossed_line, point_in_polygon


@dataclass
class TrackHistory:
    points: List[Point] = field(default_factory=list)
    class_name: str | None = None


def update_track_history(
    history_by_track: Dict[int, TrackHistory],
    track_id: int,
    point: Point,
    class_name: str,
    max_points: int = 30,
) -> TrackHistory:
    history = history_by_track.setdefault(track_id, TrackHistory())
    history.points.append(point)
    history.class_name = class_name
    if len(history.points) > max_points:
        history.points.pop(0)
    return history


def should_count_track(
    track_id: int,
    previous_point: Point,
    current_point: Point,
    counted_ids: Set[int],
    config: CountConfig,
) -> bool:
    if track_id in counted_ids:
        return False
    if not point_in_polygon(previous_point, config.roi_polygon):
        return False
    if not point_in_polygon(current_point, config.roi_polygon):
        return False
    return crossed_line(previous_point, current_point, config.count_line, config.direction)
