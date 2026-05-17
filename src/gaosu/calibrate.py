from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional

from gaosu.config import CountConfig, CountLine, FrameSize, default_config, load_config, resolve_config_path, save_config, scale_config


class ConfigEditor:
    WINDOW_NAME = "Gaosu ROI Calibration"

    def __init__(self, frame, config: CountConfig):
        import cv2

        self.cv2 = cv2
        self.frame = frame
        self.original_config = config
        self.config = config
        self.selected_handle: int | None = None
        self.handle_radius = max(8, min(frame.shape[0], frame.shape[1]) // 70)

    def run(self) -> Optional[CountConfig]:
        cv2 = self.cv2
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._mouse_callback)
        while True:
            cv2.imshow(self.WINDOW_NAME, self._draw())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                cv2.destroyWindow(self.WINDOW_NAME)
                return None
            if key in (ord("s"),):
                cv2.destroyWindow(self.WINDOW_NAME)
                return self.config
            if key in (ord("r"),):
                self.config = default_config(self.config.frame_size)

    def _mouse_callback(self, event, x, y, flags, param) -> None:
        del flags, param
        cv2 = self.cv2
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selected_handle = self._find_handle(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.selected_handle is not None:
            self._move_handle(self.selected_handle, x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.selected_handle = None

    def _find_handle(self, x: int, y: int) -> int | None:
        handles = self._all_handles()
        for index, point in enumerate(handles):
            if (point[0] - x) ** 2 + (point[1] - y) ** 2 <= self.handle_radius ** 2:
                return index
        return None

    def _move_handle(self, handle_index: int, x: int, y: int) -> None:
        width = self.config.frame_size.width
        height = self.config.frame_size.height
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        roi = list(self.config.roi_polygon)
        line = self.config.count_line
        if handle_index < 4:
            roi[handle_index] = (x, y)
        elif handle_index == 4:
            line = CountLine(start=(x, y), end=line.end)
        elif handle_index == 5:
            line = CountLine(start=line.start, end=(x, y))
        self.config = replace(self.config, roi_polygon=roi, count_line=line)
        self.config = scale_config(self.config, self.config.frame_size)

    def _all_handles(self):
        return list(self.config.roi_polygon) + [self.config.count_line.start, self.config.count_line.end]

    def _draw(self):
        import cv2
        import numpy as np

        canvas = self.frame.copy()
        roi_points = np.array(self.config.roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
        line = self.config.count_line
        cv2.polylines(canvas, [roi_points], True, (0, 255, 255), 2)
        cv2.line(canvas, line.start, line.end, (0, 0, 255), 2)
        for point in self.config.roi_polygon:
            cv2.circle(canvas, point, self.handle_radius, (0, 255, 255), -1)
        cv2.circle(canvas, line.start, self.handle_radius, (0, 0, 255), -1)
        cv2.circle(canvas, line.end, self.handle_radius, (0, 0, 255), -1)
        cv2.putText(canvas, "ROI (yellow) / COUNT LINE (red)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(canvas, "S=Save  R=Reset  Q=Quit", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive ROI and count-line calibration for highway vehicle counting.")
    parser.add_argument("--input", required=True, help="Path to the local input video.")
    parser.add_argument("--config", default="", help="Path to the count config JSON file.")
    parser.add_argument("--frame-index", type=int, default=0, help="Video frame index to use for calibration.")
    return parser.parse_args()


def load_frame(video_path: Path, frame_index: int):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = cap.read()
    cap.release()
    if not success or frame is None:
        raise RuntimeError(f"Unable to read frame {frame_index} from video: {video_path}")
    return frame


def main() -> None:
    args = parse_args()
    video_path = Path(args.input).expanduser()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    frame = load_frame(video_path, args.frame_index)
    frame_size = FrameSize(width=frame.shape[1], height=frame.shape[0])
    config_path = resolve_config_path(args.config)

    if config_path.exists():
        config = scale_config(load_config(config_path), frame_size)
    else:
        config = default_config(frame_size)

    editor = ConfigEditor(frame=frame, config=config)
    saved = editor.run()
    if saved is None:
        print("Calibration cancelled. No config saved.")
        return
    save_config(saved, config_path)
    print(f"Saved calibration config to: {config_path}")


if __name__ == "__main__":
    main()
