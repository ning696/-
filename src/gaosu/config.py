from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Sequence


ModelSize = str
Direction = str
Point = tuple[int, int]
Polygon = list[Point]

DEFAULT_CONFIG_NAME = "count_config.json"
VALID_MODEL_SIZES = {"medium", "large"}
VALID_DIRECTIONS = {"top_to_bottom"}


@dataclass(frozen=True)
class FrameSize:
    width: int
    height: int

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid frame size: {self.width}x{self.height}")


@dataclass(frozen=True)
class CountLine:
    start: Point
    end: Point


@dataclass(frozen=True)
class CountConfig:
    frame_size: FrameSize
    roi_polygon: Polygon
    count_line: CountLine
    direction: Direction = "top_to_bottom"
    vehicle_classes: list[str] = field(default_factory=lambda: ["car", "truck", "bus"])
    model_size: ModelSize = "large"
    detector_conf: float = 0.5
    tracker_activation: float = 0.35
    tracker_match_thresh: float = 0.8
    lost_track_buffer: int = 30
    minimum_consecutive_frames: int = 2

    def validate(self) -> None:
        self.frame_size.validate()
        if len(self.roi_polygon) != 4:
            raise ValueError("ROI polygon must contain exactly 4 points.")
        for x, y in self.roi_polygon:
            _validate_point(x, y, self.frame_size)
        for x, y in (self.count_line.start, self.count_line.end):
            _validate_point(x, y, self.frame_size)
        if self.count_line.start == self.count_line.end:
            raise ValueError("count_line start and end must be different points.")
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(f"Unsupported direction: {self.direction}")
        if self.model_size not in VALID_MODEL_SIZES:
            raise ValueError(f"Unsupported model size: {self.model_size}")
        if not self.vehicle_classes:
            raise ValueError("vehicle_classes must not be empty.")
        if not 0.0 < self.detector_conf <= 1.0:
            raise ValueError("detector_conf must be in (0, 1].")
        if not 0.0 < self.tracker_activation <= 1.0:
            raise ValueError("tracker_activation must be in (0, 1].")
        if not 0.0 < self.tracker_match_thresh <= 1.0:
            raise ValueError("tracker_match_thresh must be in (0, 1].")
        if self.lost_track_buffer < 1:
            raise ValueError("lost_track_buffer must be >= 1.")
        if self.minimum_consecutive_frames < 1:
            raise ValueError("minimum_consecutive_frames must be >= 1.")

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["count_line"] = {
            "start": list(self.count_line.start),
            "end": list(self.count_line.end),
        }
        payload["roi_polygon"] = [list(point) for point in self.roi_polygon]
        payload["frame_size"] = asdict(self.frame_size)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CountConfig":
        frame_size = FrameSize(**payload["frame_size"])
        roi_polygon = [_to_point(point) for point in payload["roi_polygon"]]
        count_line_payload = payload["count_line"]
        count_line = CountLine(
            start=_to_point(count_line_payload["start"]),
            end=_to_point(count_line_payload["end"]),
        )
        config = cls(
            frame_size=frame_size,
            roi_polygon=roi_polygon,
            count_line=count_line,
            direction=str(payload.get("direction", "top_to_bottom")),
            vehicle_classes=[str(name) for name in payload.get("vehicle_classes", ["car", "truck", "bus"])],
            model_size=str(payload.get("model_size", "large")).lower(),
            detector_conf=float(payload.get("detector_conf", 0.5)),
            tracker_activation=float(payload.get("tracker_activation", 0.35)),
            tracker_match_thresh=float(payload.get("tracker_match_thresh", 0.8)),
            lost_track_buffer=int(payload.get("lost_track_buffer", 30)),
            minimum_consecutive_frames=int(payload.get("minimum_consecutive_frames", 2)),
        )
        config.validate()
        return canonicalize_config(config)


def default_config(frame_size: FrameSize) -> CountConfig:
    frame_size.validate()
    width = frame_size.width
    height = frame_size.height
    roi_polygon: Polygon = [
        (int(width * 0.04), int(height * 0.18)),
        (int(width * 0.60), int(height * 0.18)),
        (int(width * 0.78), int(height * 0.96)),
        (int(width * 0.00), int(height * 0.96)),
    ]
    line = CountLine(
        start=(int(width * 0.05), int(height * 0.68)),
        end=(int(width * 0.72), int(height * 0.68)),
    )
    config = CountConfig(frame_size=frame_size, roi_polygon=roi_polygon, count_line=line)
    config.validate()
    return canonicalize_config(config)


def canonicalize_config(config: CountConfig) -> CountConfig:
    start = config.count_line.start
    end = config.count_line.end
    if start[0] > end[0] or (start[0] == end[0] and start[1] > end[1]):
        line = CountLine(start=end, end=start)
        config = CountConfig(
            frame_size=config.frame_size,
            roi_polygon=list(config.roi_polygon),
            count_line=line,
            direction=config.direction,
            vehicle_classes=list(config.vehicle_classes),
            model_size=config.model_size,
            detector_conf=config.detector_conf,
            tracker_activation=config.tracker_activation,
            tracker_match_thresh=config.tracker_match_thresh,
            lost_track_buffer=config.lost_track_buffer,
            minimum_consecutive_frames=config.minimum_consecutive_frames,
        )
    return config


def scale_config(config: CountConfig, target_size: FrameSize) -> CountConfig:
    config.validate()
    target_size.validate()
    if target_size == config.frame_size:
        return config
    scale_x = target_size.width / config.frame_size.width
    scale_y = target_size.height / config.frame_size.height

    def scale_point(point: Point) -> Point:
        return (
            clamp(round(point[0] * scale_x), 0, target_size.width - 1),
            clamp(round(point[1] * scale_y), 0, target_size.height - 1),
        )

    scaled = CountConfig(
        frame_size=target_size,
        roi_polygon=[scale_point(point) for point in config.roi_polygon],
        count_line=CountLine(
            start=scale_point(config.count_line.start),
            end=scale_point(config.count_line.end),
        ),
        direction=config.direction,
        vehicle_classes=list(config.vehicle_classes),
        model_size=config.model_size,
        detector_conf=config.detector_conf,
        tracker_activation=config.tracker_activation,
        tracker_match_thresh=config.tracker_match_thresh,
        lost_track_buffer=config.lost_track_buffer,
        minimum_consecutive_frames=config.minimum_consecutive_frames,
    )
    scaled.validate()
    return canonicalize_config(scaled)


def load_config(path: Path) -> CountConfig:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return CountConfig.from_dict(payload)


def save_config(config: CountConfig, path: Path) -> None:
    config.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(config.to_dict(), file, ensure_ascii=False, indent=2)
        file.write("\n")


def resolve_config_path(raw_path: str | None) -> Path:
    if raw_path:
        return Path(raw_path).expanduser()
    return Path(DEFAULT_CONFIG_NAME)


def _validate_point(x: int, y: int, frame_size: FrameSize) -> None:
    if not (0 <= x < frame_size.width and 0 <= y < frame_size.height):
        raise ValueError(f"Point {(x, y)} is outside frame size {frame_size.width}x{frame_size.height}")


def _to_point(raw: Sequence[int]) -> Point:
    if len(raw) != 2:
        raise ValueError(f"Point must have 2 values, got: {raw}")
    return int(raw[0]), int(raw[1])


def clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(int(value), upper))
