from __future__ import annotations

from typing import Sequence

import numpy as np

from gaosu.config import ModelSize


SUPPORTED_DEVICES = {"auto", "cuda", "cpu"}


def resolve_device(requested_device: str = "cuda") -> str:
    import torch

    normalized = requested_device.lower()
    if normalized not in SUPPORTED_DEVICES:
        supported = ", ".join(sorted(SUPPORTED_DEVICES))
        raise ValueError(f"Unsupported device: {requested_device}. Expected one of: {supported}")
    if normalized == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if normalized == "auto":
        return "cpu"

    cuda_build = getattr(torch.version, "cuda", None) or "not available"
    raise RuntimeError(
        "CUDA GPU was requested, but PyTorch cannot use CUDA. "
        "torch.cuda.is_available() is False "
        f"and torch.version.cuda is {cuda_build!r}. "
        "Install a CUDA-enabled PyTorch build, or run with --device auto or --device cpu."
    )


def build_model(model_size: ModelSize, requested_device: str = "cuda"):
    try:
        from rfdetr import RFDETRLarge, RFDETRMedium
    except ImportError as exc:  # pragma: no cover - exercised in runtime only
        raise RuntimeError(
            "RF-DETR is not installed. Install project dependencies before running the counting pipeline."
        ) from exc

    normalized = model_size.lower()
    device = resolve_device(requested_device)
    if normalized == "large":
        return RFDETRLarge(device=device)
    if normalized == "medium":
        return RFDETRMedium(device=device)
    raise ValueError(f"Unsupported model_size: {model_size}")


def allowed_class_ids(vehicle_classes: Sequence[str]) -> dict[int, str]:
    try:
        from rfdetr.util.coco_classes import COCO_CLASSES
    except ImportError as exc:  # pragma: no cover - exercised in runtime only
        raise RuntimeError("Unable to import COCO_CLASSES from RF-DETR.") from exc

    class_map = {name.lower(): class_id for class_id, name in COCO_CLASSES.items()}
    resolved: dict[int, str] = {}
    missing: list[str] = []
    for class_name in vehicle_classes:
        class_id = class_map.get(class_name.lower())
        if class_id is None:
            missing.append(class_name)
            continue
        resolved[class_id] = class_name.lower()
    if missing:
        raise ValueError(f"Unknown COCO classes in config: {missing}")
    return resolved


def filter_detections_by_class(detections, allowed_ids: set[int]):
    if len(detections) == 0:
        return detections
    mask = np.isin(detections.class_id, list(allowed_ids))
    return detections[mask]
