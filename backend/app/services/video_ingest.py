from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Child, Observation, Video
from .highlight import upsert_highlight_for_child_code
from .metrics import recompute_scores_for_date
from .tracking import (
    Detection,
    MatchResult,
    ReIDRegistry,
    TrackSample,
    TrackState,
    associate_tracks,
    clamp_bbox,
    extract_pose_angles,
    extract_appearance_feature,
    serialize_pose_keypoints,
)


@dataclass
class IngestResult:
    video_id: int
    capture_date: date
    tracks: int
    children_created: int
    observations: int
    scores_updated: int
    avg_track_quality: float | None = None
    avg_identity_confidence: float | None = None
    output_video_path: str | None = None
    output_video_url: str | None = None
    highlights_generated: int = 0
    highlight_results: list[dict[str, Any]] | None = None
    highlight_errors: list[dict[str, str]] | None = None
    reid_debug: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "capture_date": self.capture_date,
            "tracks": self.tracks,
            "children_created": self.children_created,
            "observations": self.observations,
            "scores_updated": self.scores_updated,
            "avg_track_quality": self.avg_track_quality,
            "avg_identity_confidence": self.avg_identity_confidence,
            "output_video_path": self.output_video_path,
            "output_video_url": self.output_video_url,
            "highlights_generated": self.highlights_generated,
            "highlight_results": self.highlight_results or [],
            "highlight_errors": self.highlight_errors or [],
            "reid_debug": self.reid_debug or [],
        }


@dataclass
class IngestBatchResult:
    capture_date: date
    video_count: int
    children_created: int
    observations: int
    scores_updated: int
    highlights_generated: int
    highlight_errors: list[dict[str, str]]
    results: list[IngestResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "capture_date": self.capture_date,
            "video_count": self.video_count,
            "children_created": self.children_created,
            "observations": self.observations,
            "scores_updated": self.scores_updated,
            "highlights_generated": self.highlights_generated,
            "highlight_errors": self.highlight_errors,
            "results": [item.to_dict() for item in self.results],
        }


class PersonDetector:
    def __init__(self, backend: str = "yolo", yolo_model_path: str | None = None):
        self.backend = backend.lower()
        self.hog = None
        self.model = None
        self.yolo_tracker = settings.yolo_tracker

        if self.backend == "yolo":
            yolo_cfg_dir = settings.storage_dir / ".yolo_cfg"
            yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg_dir))
            try:
                from ultralytics import YOLO  # type: ignore
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "YOLO backend requested but ultralytics is not installed. "
                    "Run: pip install -r backend/requirements.txt"
                ) from exc
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize ultralytics: {exc}") from exc
            model_path = yolo_model_path or settings.yolo_pose_model_path or settings.yolo_model_path
            model_ref: str
            candidate = Path(model_path)
            if candidate.exists():
                model_ref = str(candidate.resolve())
            else:
                workspace_guess = Path(__file__).resolve().parents[3] / candidate
                if workspace_guess.exists():
                    model_ref = str(workspace_guess.resolve())
                else:
                    model_ref = model_path
            try:
                self.model = YOLO(model_ref)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load YOLO model '{model_path}'. "
                    "Provide a local .pt path in YOLO_MODEL_PATH or allow model download."
                ) from exc
        else:
            self.backend = "hog"
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        if self.backend == "yolo":
            return self._detect_yolo(frame)
        return self._detect_hog(frame)

    def track(
        self, frame: np.ndarray
    ) -> list[tuple[int, tuple[int, int, int, int], float, dict[str, float], list[list[float]]]]:
        if self.backend != "yolo":
            raise RuntimeError("track() is only available when detector_backend=yolo")
        assert self.model is not None

        kwargs: dict[str, Any] = {
            "source": frame,
            "persist": True,
            "classes": [0],
            "tracker": self.yolo_tracker,
            "verbose": False,
            "conf": settings.yolo_confidence,
            "iou": settings.yolo_iou,
            "imgsz": settings.yolo_imgsz,
        }
        if settings.yolo_device:
            kwargs["device"] = settings.yolo_device

        results = self.model.track(**kwargs)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.xyxy is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        if boxes.id is None:
            ids = np.full(shape=(len(xyxy),), fill_value=-1, dtype=np.int32)
        else:
            ids = boxes.id.cpu().numpy().astype(np.int32)

        keypoint_data = None
        if getattr(results[0], "keypoints", None) is not None and results[0].keypoints.data is not None:
            keypoint_data = results[0].keypoints.data.cpu().numpy()

        tracks: list[tuple[int, tuple[int, int, int, int], float, dict[str, float], list[list[float]]]] = []
        for idx, (track_id, box, score) in enumerate(zip(ids, xyxy, conf)):
            x1, y1, x2, y2 = box.tolist()
            if (x2 - x1) * (y2 - y1) < 1500:
                continue
            raw_keypoints = keypoint_data[idx] if keypoint_data is not None and idx < len(keypoint_data) else None
            pose_angles = extract_pose_angles(raw_keypoints) if raw_keypoints is not None else {}
            pose_keypoints = serialize_pose_keypoints(raw_keypoints)
            tracks.append((int(track_id), (int(x1), int(y1), int(x2), int(y2)), float(score), pose_angles, pose_keypoints))
        return tracks

    def _detect_hog(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        assert self.hog is not None
        rects, weights = self.hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.03,
        )
        detections: list[tuple[tuple[int, int, int, int], float]] = []
        for rect, conf in zip(rects, weights):
            x, y, w, h = rect
            if w * h < 1500:
                continue
            detections.append(((int(x), int(y), int(x + w), int(y + h)), float(conf)))
        return detections

    def _detect_yolo(self, frame: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        assert self.model is not None
        kwargs: dict[str, Any] = {
            "source": frame,
            "classes": [0],
            "verbose": False,
            "conf": settings.yolo_confidence,
            "iou": settings.yolo_iou,
            "imgsz": settings.yolo_imgsz,
        }
        if settings.yolo_device:
            kwargs["device"] = settings.yolo_device
        results = self.model.predict(**kwargs)

        detections: list[tuple[tuple[int, int, int, int], float]] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        for box, score in zip(xyxy, conf):
            x1, y1, x2, y2 = box.tolist()
            if (x2 - x1) * (y2 - y1) < 1500:
                continue
            detections.append(((int(x1), int(y1), int(x2), int(y2)), float(score)))
        return detections


def _resolve_video_path(video_path: str | Path) -> Path:
    path = Path(video_path)
    if path.exists():
        return path.resolve()

    input_guess = settings.input_video_dir / path
    if input_guess.exists():
        return input_guess.resolve()

    workspace_guess = Path(__file__).resolve().parents[3] / path
    if workspace_guess.exists():
        return workspace_guess.resolve()

    mounted_guess = Path("/workspace") / path
    if mounted_guess.exists():
        return mounted_guess.resolve()

    raise FileNotFoundError(f"Video file not found: {video_path}")


def _save_snapshot(frame: np.ndarray, bbox: tuple[int, int, int, int], filename: str) -> str | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    x1 -= int(bw * settings.snapshot_expand_x)
    x2 += int(bw * settings.snapshot_expand_x)
    y1 -= int(bh * settings.snapshot_expand_top)
    y2 += int(bh * settings.snapshot_expand_bottom)
    x1, y1, x2, y2 = clamp_bbox((x1, y1, x2, y2), w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    max_size = max(64, settings.snapshot_max_size)
    max_side = max(crop.shape[0], crop.shape[1])
    if max_side > max_size:
        scale = max_size / float(max_side)
        new_w = max(1, int(crop.shape[1] * scale))
        new_h = max(1, int(crop.shape[0] * scale))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out_path = settings.storage_dir / "snapshots" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, crop)
    if not ok:
        return None
    try:
        encoded.tofile(str(out_path))
    except Exception:
        return None
    return str(Path("snapshots") / filename).replace("\\", "/")


def _discard_snapshot(snapshot_path: str | None) -> None:
    if not snapshot_path:
        return
    try:
        (settings.storage_dir / snapshot_path).unlink(missing_ok=True)
    except Exception:
        pass


def _create_child(db: Session, embedding: np.ndarray) -> Child:
    embedding_list = embedding.tolist()
    child = Child(code="PENDING", embedding=embedding_list, embedding_bank=[embedding_list])
    db.add(child)
    db.flush()
    child.code = f"C{child.id:04d}"
    return child


def _build_reid_state(db: Session) -> tuple[ReIDRegistry, dict[int, Child]]:
    registry = ReIDRegistry(threshold=settings.reid_match_threshold)
    existing_children = db.query(Child).all()
    registry.load((child.id, child.embedding, child.embedding_bank) for child in existing_children)
    return registry, {child.id: child for child in existing_children}


def _build_video_writer(path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, Path]:
    candidates = [
        (path.with_suffix(".avi"), "XVID"),
        (path.with_suffix(".avi"), "MJPG"),
        (path.with_suffix(".mp4"), "mp4v"),
    ]
    for candidate_path, codec in candidates:
        writer = cv2.VideoWriter(
            str(candidate_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            size,
        )
        if writer.isOpened():
            return writer, candidate_path
        writer.release()
    raise RuntimeError(f"Unable to create annotated video in: {path.parent}")


def _track_color(track_id: int) -> tuple[int, int, int]:
    palette = [
        (255, 99, 132),
        (54, 162, 235),
        (255, 206, 86),
        (75, 192, 192),
        (153, 102, 255),
        (255, 159, 64),
        (46, 204, 113),
        (231, 76, 60),
    ]
    return palette[track_id % len(palette)]


def _lerp_bbox(a: tuple[int, int, int, int], b: tuple[int, int, int, int], t: float) -> tuple[int, int, int, int]:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return (
        int(round(ax1 + (bx1 - ax1) * t)),
        int(round(ay1 + (by1 - ay1) * t)),
        int(round(ax2 + (bx2 - ax2) * t)),
        int(round(ay2 + (by2 - ay2) * t)),
    )


def _smooth_bbox_sequence(
    records: list[tuple[int, tuple[int, int, int, int], float, str, bool]]
) -> list[tuple[int, tuple[int, int, int, int], float, str, bool]]:
    if not records:
        return records

    alpha = min(1.0, max(0.0, settings.track_smoothing_alpha))
    smoothed: list[tuple[int, tuple[int, int, int, int], float, str, bool]] = []
    state: np.ndarray | None = None

    for frame_index, bbox, confidence, child_code, inferred in records:
        current = np.array(bbox, dtype=np.float32)
        if state is None:
            state = current
        else:
            state = alpha * current + (1.0 - alpha) * state
        smooth_bbox = tuple(int(round(v)) for v in state.tolist())
        smoothed.append((frame_index, smooth_bbox, confidence, child_code, inferred))
    return smoothed


def _build_render_annotations(
    tracks: list[TrackState],
    track_labels: dict[int, str],
    track_identity_confidence: dict[int, float],
) -> dict[int, list[tuple[int, tuple[int, int, int, int], float, str, float, bool, list[list[float]] | None]]]:
    annotations: dict[int, list[tuple[int, tuple[int, int, int, int], float, str, float, bool, list[list[float]] | None]]] = {}
    max_gap = max(1, settings.track_interpolation_max_gap_frames)

    for track in tracks:
        child_code = track_labels.get(track.local_id, f"T{track.local_id}")
        ordered = sorted(track.samples, key=lambda sample: sample.frame_index)
        if not ordered:
            continue

        dense_records: list[tuple[int, tuple[int, int, int, int], float, str, bool]] = []
        identity_confidence = track_identity_confidence.get(track.local_id, 0.0)
        sample_keypoints_by_frame = {
            sample.frame_index: sample.pose_keypoints
            for sample in ordered
            if sample.pose_keypoints
        }
        for idx, sample in enumerate(ordered):
            dense_records.append((sample.frame_index, sample.bbox, float(sample.confidence), child_code, False))
            if idx + 1 >= len(ordered):
                continue

            nxt = ordered[idx + 1]
            gap = nxt.frame_index - sample.frame_index
            if gap <= 1 or gap > max_gap:
                continue

            for step in range(1, gap):
                t = step / float(gap)
                dense_records.append(
                    (
                        sample.frame_index + step,
                        _lerp_bbox(sample.bbox, nxt.bbox, t),
                        float(sample.confidence + (nxt.confidence - sample.confidence) * t),
                        child_code,
                        True,
                    )
                )

        for frame_index, bbox, confidence, code, inferred in _smooth_bbox_sequence(
            sorted(dense_records, key=lambda item: item[0])
        ):
            annotations.setdefault(frame_index, []).append(
                (
                    track.local_id,
                    bbox,
                    confidence,
                    code,
                    identity_confidence,
                    inferred,
                    sample_keypoints_by_frame.get(frame_index),
                )
            )

    return annotations


def _draw_pose_skeleton(
    frame: np.ndarray,
    keypoints: list[list[float]] | None,
    color: tuple[int, int, int],
) -> None:
    if not keypoints or len(keypoints) < 17:
        return

    skeleton_edges = [
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 6),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]
    major_points = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

    def _pt(idx: int) -> tuple[int, int] | None:
        if idx >= len(keypoints):
            return None
        x, y, conf = keypoints[idx]
        if conf <= 0.0:
            return None
        return (int(round(x)), int(round(y)))

    for a_idx, b_idx in skeleton_edges:
        pt_a = _pt(a_idx)
        pt_b = _pt(b_idx)
        if pt_a is None or pt_b is None:
            continue
        cv2.line(frame, pt_a, pt_b, color, 2, cv2.LINE_AA)

    for idx in major_points:
        pt = _pt(idx)
        if pt is None:
            continue
        cv2.circle(frame, pt, 3, color, -1, cv2.LINE_AA)


def _render_output_video(
    source_path: Path,
    capture_date: date,
    video_id: int,
    fps: float,
    tracks: list[TrackState],
    track_labels: dict[int, str],
    track_identity_confidence: dict[int, float],
) -> tuple[str | None, str | None]:
    annotations = _build_render_annotations(tracks, track_labels, track_identity_confidence)
    if not annotations:
        return None, None

    settings.output_video_dir.mkdir(parents=True, exist_ok=True)
    output_name = f"{capture_date}_video_{video_id}_annotated"
    output_path = settings.output_video_dir / output_name

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to reopen video for annotation: {source_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    use_fps = fps if fps > 0 else 30.0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Unable to determine video size for annotation: {source_path}")

    writer, actual_output_path = _build_video_writer(output_path, use_fps, (width, height))

    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            for track_id, bbox, confidence, child_code, identity_confidence, inferred, pose_keypoints in annotations.get(frame_idx, []):
                x1, y1, x2, y2 = bbox
                color = _track_color(track_id)
                label = f"{child_code} | T{track_id} | D{confidence:.2f} | I{identity_confidence:.2f}"
                thickness = 1 if inferred else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                if not inferred:
                    _draw_pose_skeleton(frame, pose_keypoints, color)

                (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                box_top = max(0, y1 - text_h - baseline - 8)
                box_bottom = max(text_h + baseline + 6, y1)
                cv2.rectangle(
                    frame,
                    (x1, box_top),
                    (min(width - 1, x1 + text_w + 10), min(height - 1, box_bottom)),
                    color,
                    -1,
                )
                cv2.putText(
                    frame,
                    label,
                    (x1 + 5, max(text_h + 2, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            summary = f"Tracked children: {len(track_labels)}"
            cv2.putText(
                frame,
                summary,
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (35, 48, 66),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            frame_idx += 1
    finally:
        writer.release()
        cap.release()

    return str(actual_output_path), f"/output_videos/{actual_output_path.name}"


def _collect_tracks_hog(
    cap: cv2.VideoCapture,
    detector: PersonDetector,
    fps: float,
    stride: int,
    capture_date: date,
    video_id: int,
) -> list[TrackState]:
    active_tracks: dict[int, TrackState] = {}
    finished_tracks: list[TrackState] = []
    next_track_id = 1
    max_missed_frames = max(1, int(0.8 * fps / stride))
    snapshot_interval = max(0.1, settings.snapshot_interval_sec)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        timestamp_sec = frame_idx / fps
        raw_dets = detector.detect(frame)
        detections: list[Detection] = []
        for bbox, conf in raw_dets:
            feat = extract_appearance_feature(frame, bbox)
            detections.append(Detection(bbox=bbox, confidence=conf, feature=feat))

        track_list = list(active_tracks.values())
        matches, unmatched_tracks, unmatched_dets = associate_tracks(track_list, detections, min_score=0.32)

        for track_i, det_i in matches:
            track = track_list[track_i]
            det = detections[det_i]
            sample = TrackSample(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=det.bbox,
                confidence=det.confidence,
            )
            if timestamp_sec - track.last_snapshot_ts >= snapshot_interval:
                fname = f"{capture_date}_v{video_id}_t{track.local_id}_{frame_idx}.jpg"
                sample.snapshot_path = _save_snapshot(frame, det.bbox, fname)
                track.last_snapshot_ts = timestamp_sec
            track.add_sample(sample, det.feature)

        for track_i in unmatched_tracks:
            track = track_list[track_i]
            track.missed_frames += 1
            if track.missed_frames > max_missed_frames:
                finished_tracks.append(track)
                active_tracks.pop(track.local_id, None)

        for det_i in unmatched_dets:
            det = detections[det_i]
            track = TrackState(local_id=next_track_id)
            next_track_id += 1
            sample = TrackSample(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=det.bbox,
                confidence=det.confidence,
            )
            if timestamp_sec - track.last_snapshot_ts >= snapshot_interval:
                fname = f"{capture_date}_v{video_id}_t{track.local_id}_{frame_idx}.jpg"
                sample.snapshot_path = _save_snapshot(frame, det.bbox, fname)
                track.last_snapshot_ts = timestamp_sec
            track.add_sample(sample, det.feature)
            active_tracks[track.local_id] = track

        frame_idx += 1

    finished_tracks.extend(active_tracks.values())
    return [track for track in finished_tracks if len(track.samples) >= settings.min_track_samples]


def _collect_tracks_yolo_bytetrack(
    cap: cv2.VideoCapture,
    detector: PersonDetector,
    fps: float,
    stride: int,
    capture_date: date,
    video_id: int,
) -> list[TrackState]:
    tracks_by_id: dict[int, TrackState] = {}
    fallback_track_id = 1_000_000
    snapshot_interval = max(0.1, settings.snapshot_interval_sec)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        timestamp_sec = frame_idx / fps
        tracked = detector.track(frame)
        for track_id, bbox, conf, pose_angles, pose_keypoints in tracked:
            if track_id < 0:
                track_id = fallback_track_id
                fallback_track_id += 1

            feat = extract_appearance_feature(frame, bbox)
            track = tracks_by_id.get(track_id)
            if track is None:
                track = TrackState(local_id=track_id)
                tracks_by_id[track_id] = track

            sample = TrackSample(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=bbox,
                confidence=conf,
                pose_angles=pose_angles or None,
                pose_keypoints=pose_keypoints or None,
            )

            if timestamp_sec - track.last_snapshot_ts >= snapshot_interval:
                fname = f"{capture_date}_v{video_id}_t{track.local_id}_{frame_idx}.jpg"
                sample.snapshot_path = _save_snapshot(frame, bbox, fname)
                track.last_snapshot_ts = timestamp_sec

            track.add_sample(sample, feat)

        frame_idx += 1

    return [track for track in tracks_by_id.values() if len(track.samples) >= settings.min_track_samples]


def _persist_tracks(
    db: Session,
    tracks: list[TrackState],
    video_id: int,
    registry: ReIDRegistry | None = None,
    child_cache: dict[int, Child] | None = None,
) -> tuple[int, int, dict[int, str], dict[int, float], float, float, list[dict[str, Any]]]:
    if registry is None or child_cache is None:
        registry, child_cache = _build_reid_state(db)

    children_created = 0
    observations_written = 0
    track_labels: dict[int, str] = {}
    track_identity_confidence: dict[int, float] = {}
    snapshot_counts: dict[int, int] = {}
    track_qualities: list[float] = []
    assignment_confidences: list[float] = []
    reid_debug: list[dict[str, Any]] = []

    for track in tracks:
        emb = track.embedding()
        representative_embeddings = track.representative_embeddings()
        track_quality = track.quality_score()
        track_qualities.append(track_quality)
        match: MatchResult = registry.match_track_result(
            representative_embeddings or [emb],
            track_quality=track_quality,
            margin_scale=settings.reid_margin_scale,
        )
        child_id = match.child_id
        if child_id is None:
            child = _create_child(db, emb)
            child_id = child.id
            children_created += 1
            child_cache[child_id] = child
            merged = registry.upsert(child_id, emb)
            child.embedding = merged.tolist()
            child.embedding_bank = registry.get_bank(child_id)
            identity_confidence = max(
                settings.reid_new_child_base_confidence,
                settings.reid_new_child_base_confidence + 0.30 * track_quality,
            )
        else:
            merged = registry.upsert(child_id, emb)
            child = child_cache.get(child_id)
            if child is not None:
                child.embedding = merged.tolist()
                child.embedding_bank = registry.get_bank(child_id)
            identity_confidence = match.confidence

        child = child_cache.get(child_id)
        child_code = child.code if child is not None else f"C{child_id:04d}"
        track_labels[track.local_id] = child_code
        track_identity_confidence[track.local_id] = float(min(1.0, identity_confidence))
        assignment_confidences.append(track_identity_confidence[track.local_id])
        reid_debug.append(
            {
                "track_local_id": track.local_id,
                "assigned_child_id": child_id,
                "assigned_child_code": child_code,
                "is_new_child": match.is_new_child,
                "track_quality": round(track_quality, 4),
                "similarity": round(match.similarity, 4),
                "effective_threshold": round(match.effective_threshold, 4),
                "bank_score": round(match.bank_score, 4),
                "prototype_score": round(match.prototype_score, 4),
                "margin": round(match.margin, 4),
                "identity_confidence": round(track_identity_confidence[track.local_id], 4),
                "sample_count": len(track.samples),
                "temporal_span_sec": round(track.temporal_span_sec(), 3),
                "representative_embedding_count": len(representative_embeddings),
            }
        )

        for sample in track.samples:
            if sample.snapshot_path:
                used = snapshot_counts.get(child_id, 0)
                if used >= settings.snapshot_max_per_child:
                    _discard_snapshot(sample.snapshot_path)
                    sample.snapshot_path = None
                else:
                    snapshot_counts[child_id] = used + 1

            obs = Observation(
                video_id=video_id,
                child_id=child_id,
                frame_index=sample.frame_index,
                timestamp_sec=sample.timestamp_sec,
                bbox_x1=float(sample.bbox[0]),
                bbox_y1=float(sample.bbox[1]),
                bbox_x2=float(sample.bbox[2]),
                bbox_y2=float(sample.bbox[3]),
                confidence=float(sample.confidence),
                track_local_id=track.local_id,
                pose_angles=sample.pose_angles,
                image_path=sample.snapshot_path,
            )
            db.add(obs)
            observations_written += 1

    avg_track_quality = float(np.mean(track_qualities)) if track_qualities else 0.0
    avg_identity_confidence = float(np.mean(assignment_confidences)) if assignment_confidences else 0.0
    return (
        children_created,
        observations_written,
        track_labels,
        track_identity_confidence,
        avg_track_quality,
        avg_identity_confidence,
        reid_debug,
    )


def _ingest_video_internal(
    db: Session,
    video_path: str | Path,
    capture_date: date | None = None,
    detector_backend: str | None = None,
    frame_stride: int | None = None,
    output_video: bool = False,
    registry: ReIDRegistry | None = None,
    child_cache: dict[int, Child] | None = None,
    recompute_scores: bool = True,
    auto_commit: bool = True,
) -> IngestResult:
    source_path = _resolve_video_path(video_path)
    use_date = capture_date or datetime.now().date()
    stride = max(1, frame_stride if frame_stride is not None else settings.frame_stride)
    backend = (detector_backend or settings.detector_backend).lower()

    settings.snapshot_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {source_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video = Video(
        source_path=str(source_path),
        capture_date=use_date,
        fps=fps,
        frame_count=frame_count,
    )
    db.add(video)
    db.flush()

    model_path = settings.yolo_pose_model_path if backend == "yolo" else settings.yolo_model_path
    detector = PersonDetector(backend=backend, yolo_model_path=model_path)
    try:
        if backend == "yolo":
            tracks = _collect_tracks_yolo_bytetrack(cap, detector, fps, stride, use_date, video.id)
        else:
            tracks = _collect_tracks_hog(cap, detector, fps, stride, use_date, video.id)
    finally:
        cap.release()
    (
        children_created,
        observations_written,
        track_labels,
        track_identity_confidence,
        avg_track_quality,
        avg_identity_confidence,
        reid_debug,
    ) = _persist_tracks(db, tracks, video.id, registry=registry, child_cache=child_cache)

    scores_updated = recompute_scores_for_date(db, use_date) if recompute_scores else 0
    highlight_results: list[dict[str, Any]] = []
    highlight_errors: list[dict[str, str]] = []
    if settings.auto_generate_highlights and recompute_scores:
        child_codes = sorted(set(track_labels.values()))
        for child_code in child_codes:
            try:
                highlight = upsert_highlight_for_child_code(
                    db=db,
                    child_code=child_code,
                    score_date=use_date,
                    duration_sec=settings.highlight_duration_sec,
                    with_overlay=settings.highlight_with_overlay,
                )
                highlight_results.append(highlight.to_dict())
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                highlight_errors.append({"child_code": child_code, "error": str(exc)})
    output_video_path: str | None = None
    output_video_url: str | None = None
    if output_video:
        output_video_path, output_video_url = _render_output_video(
            source_path=source_path,
            capture_date=use_date,
            video_id=video.id,
            fps=fps,
            tracks=tracks,
            track_labels=track_labels,
            track_identity_confidence=track_identity_confidence,
        )
    if auto_commit:
        db.commit()

    return IngestResult(
        video_id=video.id,
        capture_date=use_date,
        tracks=len(tracks),
        children_created=children_created,
        observations=observations_written,
        scores_updated=scores_updated,
        avg_track_quality=round(avg_track_quality, 3),
        avg_identity_confidence=round(avg_identity_confidence, 3),
        output_video_path=output_video_path,
        output_video_url=output_video_url,
        highlights_generated=len(highlight_results),
        highlight_results=highlight_results,
        highlight_errors=highlight_errors,
        reid_debug=reid_debug,
    )


def ingest_video(
    db: Session,
    video_path: str | Path,
    capture_date: date | None = None,
    detector_backend: str | None = None,
    frame_stride: int | None = None,
    output_video: bool = False,
) -> IngestResult:
    return _ingest_video_internal(
        db=db,
        video_path=video_path,
        capture_date=capture_date,
        detector_backend=detector_backend,
        frame_stride=frame_stride,
        output_video=output_video,
        recompute_scores=True,
        auto_commit=True,
    )


def ingest_videos(
    db: Session,
    video_paths: list[str | Path],
    capture_date: date | None = None,
    detector_backend: str | None = None,
    frame_stride: int | None = None,
    output_video: bool = False,
) -> IngestBatchResult:
    if not video_paths:
        raise ValueError("No video paths provided")

    use_date = capture_date or datetime.now().date()
    registry, child_cache = _build_reid_state(db)
    results: list[IngestResult] = []

    for video_path in video_paths:
        result = _ingest_video_internal(
            db=db,
            video_path=video_path,
            capture_date=use_date,
            detector_backend=detector_backend,
            frame_stride=frame_stride,
            output_video=output_video,
            registry=registry,
            child_cache=child_cache,
            recompute_scores=False,
            auto_commit=False,
        )
        results.append(result)

    scores_updated = recompute_scores_for_date(db, use_date)
    highlight_results_total = 0
    highlight_errors: list[dict[str, str]] = []

    if settings.auto_generate_highlights:
        child_codes = [
            code
            for (code,) in (
                db.query(Child.code)
                .join(Observation, Observation.child_id == Child.id)
                .join(Video, Observation.video_id == Video.id)
                .filter(Video.capture_date == use_date)
                .distinct()
                .order_by(Child.code.asc())
                .all()
            )
        ]
        for child_code in child_codes:
            try:
                highlight = upsert_highlight_for_child_code(
                    db=db,
                    child_code=child_code,
                    score_date=use_date,
                    duration_sec=settings.highlight_duration_sec,
                    with_overlay=settings.highlight_with_overlay,
                )
                highlight_results_total += 1
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                highlight_errors.append({"child_code": child_code, "error": str(exc)})

    for result in results:
        result.scores_updated = scores_updated
        result.highlight_results = []
        result.highlight_errors = []

    db.commit()
    return IngestBatchResult(
        capture_date=use_date,
        video_count=len(results),
        children_created=sum(item.children_created for item in results),
        observations=sum(item.observations for item in results),
        scores_updated=scores_updated,
        highlights_generated=highlight_results_total,
        highlight_errors=highlight_errors,
        results=results,
    )
