from __future__ import annotations

from typing import Iterable

from gaosu.config import CountLine, Point, Polygon


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    x, y = point
    inside = False
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1
        )
        if intersects:
            inside = not inside
    return inside


def line_side(point: Point, line: CountLine) -> float:
    x1, y1 = line.start
    x2, y2 = line.end
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def crossed_line(previous: Point, current: Point, line: CountLine, direction: str) -> bool:
    previous_side = line_side(previous, line)
    current_side = line_side(current, line)
    if direction == "top_to_bottom":
        return previous_side < 0 <= current_side
    raise ValueError(f"Unsupported direction: {direction}")


def bbox_bottom_center(xyxy: Iterable[float]) -> Point:
    x1, _, x2, y2 = xyxy
    return int(round((x1 + x2) / 2.0)), int(round(y2))
