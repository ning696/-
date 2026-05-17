from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from gaosu.config import CountConfig, FrameSize, load_config, resolve_config_path, scale_config
from gaosu.counting import TrackHistory, should_count_track, update_track_history
from gaosu.detector import allowed_class_ids, build_model, filter_detections_by_class, resolve_device
from gaosu.geometry import bbox_bottom_center, point_in_polygon
from gaosu.io_utils import VideoResult, collect_video_files, create_run_output_dir, write_summary_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count vehicles passing through a configured left-lane ROI in local videos.")
    parser.add_argument("--input", required=True, help="Input video path or directory containing videos.")
    parser.add_argument("--config", default="", help="Path to the count config JSON file.")
    parser.add_argument("--output-root", default="outputs", help="Root directory where run outputs will be created.")
    parser.add_argument(
        "--device",
        choices=["cuda", "auto", "cpu"],
        default="cuda",
        help="Inference device. Default requires CUDA GPU; use auto to fall back to CPU.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=50,
        help="Print progress every N frames. Use 0 to disable progress logs.",
    )
    parser.add_argument("--show", action="store_true", help="Display annotated frames while processing.")
    return parser.parse_args()


def should_log_progress(total_frames: int, progress_interval: int) -> bool:
    return progress_interval > 0 and total_frames % progress_interval == 0


def format_progress_message(
    video_name: str,
    total_frames: int,
    total_count: int,
    current_count: int,
    avg_fps: float,
) -> str:
    return (
        f"Processing {video_name}: frames={total_frames}, current={current_count}, "
        f"total_count={total_count}, avg_fps={avg_fps:.1f}"
    )


def process_video(
    video_path: Path,
    config: CountConfig,
    config_path: Path,
    model,
    output_dir: Path,
    show: bool,
    progress_interval: int,
) -> VideoResult:
    import cv2
    import supervision as sv

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    frame_size = FrameSize(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    scaled_config = scale_config(config, frame_size)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = 0
    total_count = 0

    tracker = sv.ByteTrack(
        track_activation_threshold=scaled_config.tracker_activation,
        lost_track_buffer=scaled_config.lost_track_buffer,
        minimum_matching_threshold=scaled_config.tracker_match_thresh,
        minimum_consecutive_frames=scaled_config.minimum_consecutive_frames,
        frame_rate=max(1, round(fps)),
    )
    allowed_ids = allowed_class_ids(scaled_config.vehicle_classes)
    counted_ids: set[int] = set()
    track_histories: Dict[int, TrackHistory] = {}
    track_last_seen: Dict[int, int] = {}

    output_path = output_dir / f"{video_path.stem}_annotated.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_size.width, frame_size.height),
    )

    start_time = time.time()
    print(f"Processing {video_path.name}: output={output_path}", flush=True)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            total_frames += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = model.predict(rgb_frame, threshold=scaled_config.detector_conf)
            detections = filter_detections_by_class(detections, set(allowed_ids.keys()))
            detections = filter_detections_by_roi(detections, scaled_config)
            tracked_detections = tracker.update_with_detections(detections)

            current_count = len(tracked_detections)
            labels = []
            active_track_ids: set[int] = set()
            tracker_ids = getattr(tracked_detections, "tracker_id", None)
            if tracker_ids is None:
                tracker_ids = []
            for index, xyxy in enumerate(tracked_detections.xyxy):
                tracker_id = int(tracker_ids[index])
                active_track_ids.add(tracker_id)
                track_last_seen[tracker_id] = total_frames
                class_id = int(tracked_detections.class_id[index])
                class_name = allowed_ids[class_id]
                point = bbox_bottom_center(xyxy)
                history = update_track_history(track_histories, tracker_id, point, class_name)
                if len(history.points) >= 2 and should_count_track(
                    track_id=tracker_id,
                    previous_point=history.points[-2],
                    current_point=history.points[-1],
                    counted_ids=counted_ids,
                    config=scaled_config,
                ):
                    counted_ids.add(tracker_id)
                    total_count += 1
                labels.append(f"#{tracker_id} {class_name}")

            annotated = annotate_frame(
                frame=frame,
                config=scaled_config,
                detections=tracked_detections,
                labels=labels,
                histories=track_histories,
                active_track_ids=active_track_ids,
                total_count=total_count,
                current_count=current_count,
                fps_text=total_frames / max(time.time() - start_time, 1e-6),
            )
            writer.write(annotated)
            if should_log_progress(total_frames, progress_interval):
                print(
                    format_progress_message(
                        video_name=video_path.name,
                        total_frames=total_frames,
                        total_count=total_count,
                        current_count=current_count,
                        avg_fps=total_frames / max(time.time() - start_time, 1e-6),
                    ),
                    flush=True,
                )
            if show:
                cv2.imshow("Gaosu Count", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            cleanup_stale_tracks(
                histories=track_histories,
                last_seen=track_last_seen,
                current_frame=total_frames,
                max_inactive_frames=scaled_config.lost_track_buffer,
            )
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    avg_fps = total_frames / max(time.time() - start_time, 1e-6)
    return VideoResult(
        video_name=video_path.name,
        total_frames=total_frames,
        total_count=total_count,
        avg_fps=avg_fps,
        output_path=str(output_path),
        config_path=str(config_path.resolve()),
        model_size=scaled_config.model_size,
    )


def cleanup_stale_tracks(histories, last_seen, current_frame: int, max_inactive_frames: int) -> None:
    stale_ids = [
        track_id
        for track_id, frame_index in last_seen.items()
        if current_frame - frame_index > max_inactive_frames
    ]
    for track_id in stale_ids:
        histories.pop(track_id, None)
        last_seen.pop(track_id, None)


def filter_detections_by_roi(detections, config: CountConfig):
    import numpy as np

    if len(detections) == 0:
        return detections
    keep_mask = []
    for xyxy in detections.xyxy:
        point = bbox_bottom_center(xyxy)
        keep_mask.append(point_in_polygon(point, config.roi_polygon))
    return detections[np.asarray(keep_mask, dtype=bool)]


def annotate_frame(frame, config: CountConfig, detections, labels, histories, active_track_ids, total_count, current_count, fps_text):
    import cv2
    import numpy as np

    annotated = frame.copy()
    roi_points = np.array(config.roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(annotated, [roi_points], True, (0, 255, 255), 2)
    cv2.line(annotated, config.count_line.start, config.count_line.end, (0, 0, 255), 2)
    cv2.circle(annotated, config.count_line.start, 6, (0, 0, 255), -1)
    cv2.circle(annotated, config.count_line.end, 6, (0, 0, 255), -1)

    if len(detections) > 0:
        for index, xyxy in enumerate(detections.xyxy):
            x1, y1, x2, y2 = [int(round(value)) for value in xyxy]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                labels[index],
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

    for track_id in active_track_ids:
        history = histories.get(track_id)
        if history is None:
            continue
        if len(history.points) < 2:
            continue
        points = np.array(history.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [points], False, (255, 0, 0), 2)

    cv2.putText(annotated, f"Current: {current_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(annotated, f"Total: {total_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(annotated, f"FPS: {fps_text:.1f}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return annotated


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser()
    config_path = resolve_config_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}. Run calibration first.")

    config = load_config(config_path)
    videos = collect_video_files(input_path)
    device = resolve_device(args.device)
    print(
        f"Loading RF-DETR {config.model_size} model on {device}. "
        "The first run may take a while if weights need to be downloaded.",
        flush=True,
    )
    model = build_model(config.model_size, requested_device=device)
    print("RF-DETR model loaded.", flush=True)
    output_dir = create_run_output_dir(Path(args.output_root))

    results: List[VideoResult] = []
    for video_path in videos:
        result = process_video(
            video_path=video_path,
            config=config,
            config_path=config_path,
            model=model,
            output_dir=output_dir,
            show=args.show,
            progress_interval=args.progress_interval,
        )
        results.append(result)
        print(f"Processed {video_path.name}: total_count={result.total_count}, avg_fps={result.avg_fps:.1f}", flush=True)

    summary_path = write_summary_csv(results, output_dir)
    print(f"Saved summary to: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
