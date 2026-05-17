from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mts", ".m4v", ".wmv"}


@dataclass(frozen=True)
class VideoResult:
    video_name: str
    total_frames: int
    total_count: int
    avg_fps: float
    output_path: str
    config_path: str
    model_size: str
    per_class_counts: dict[str, int] | None = None


def collect_video_files(input_path: Path) -> List[Path]:
    input_path = input_path.expanduser()
    if input_path.is_file():
        if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video file: {input_path}")
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if not input_path.is_dir():
        raise ValueError(f"Input path is not a directory: {input_path}")
    videos = sorted(
        path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"No supported videos found in directory: {input_path}")
    return videos


def create_run_output_dir(root: Path | None = None) -> Path:
    base = (root or Path("outputs")).expanduser()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_summary_csv(results: Iterable[VideoResult], output_dir: Path) -> Path:
    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "video_name",
                "total_frames",
                "total_count",
                "avg_fps",
                "output_path",
                "config_path",
                "model_size",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.video_name,
                    result.total_frames,
                    result.total_count,
                    f"{result.avg_fps:.2f}",
                    result.output_path,
                    result.config_path,
                    result.model_size,
                ]
            )
    return summary_path
