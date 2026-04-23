from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable

import cv2
import numpy as np

from ..config import settings

BBox = tuple[int, int, int, int]
HANDCRAFT_FEATURE_DIM = 276
DEEP_FEATURE_DIM = 512
FEATURE_DIM = HANDCRAFT_FEATURE_DIM + DEEP_FEATURE_DIM


@dataclass
class Detection:
    bbox: BBox
    confidence: float
    feature: np.ndarray


@dataclass
class MatchResult:
    child_id: int | None
    similarity: float
    margin: float
    confidence: float
    is_new_child: bool
    effective_threshold: float = 0.0
    bank_score: float = 0.0
    prototype_score: float = 0.0


@dataclass
class TrackSample:
    frame_index: int
    timestamp_sec: float
    bbox: BBox
    confidence: float
    pose_angles: dict[str, float] | None = None
    pose_keypoints: list[list[float]] | None = None
    snapshot_path: str | None = None


@dataclass
class TrackState:
    local_id: int
    samples: list[TrackSample] = field(default_factory=list)
    feature_bank: list[np.ndarray] = field(default_factory=list)
    last_bbox: BBox | None = None
    last_frame_index: int = -1
    missed_frames: int = 0
    last_snapshot_ts: float = -1e9

    def add_sample(self, sample: TrackSample, feature: np.ndarray) -> None:
        self.samples.append(sample)
        self.feature_bank.append(feature)
        self.last_bbox = sample.bbox
        self.last_frame_index = sample.frame_index
        self.missed_frames = 0

    def embedding(self) -> np.ndarray:
        if not self.feature_bank:
            return np.zeros(FEATURE_DIM, dtype=np.float32)
        stacked = np.vstack(self.feature_bank)
        mean_vec = stacked.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm < 1e-8:
            return mean_vec.astype(np.float32)
        return (mean_vec / norm).astype(np.float32)

    def mean_confidence(self) -> float:
        if not self.samples:
            return 0.0
        return float(np.mean([sample.confidence for sample in self.samples]))

    def temporal_span_sec(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return float(self.samples[-1].timestamp_sec - self.samples[0].timestamp_sec)

    def quality_score(self) -> float:
        sample_count = len(self.samples)
        sample_component = min(1.0, sample_count / 30.0)
        confidence_component = min(1.0, max(0.0, self.mean_confidence()))
        span_component = min(1.0, self.temporal_span_sec() / 8.0)
        return float(0.45 * sample_component + 0.35 * confidence_component + 0.20 * span_component)

    def representative_embeddings(self, max_samples: int = 6) -> list[np.ndarray]:
        if not self.feature_bank:
            return []
        if len(self.feature_bank) <= max_samples:
            return [feature.astype(np.float32) for feature in self.feature_bank]

        indices = np.linspace(0, len(self.feature_bank) - 1, num=max_samples, dtype=int)
        representatives: list[np.ndarray] = []
        for idx in indices.tolist():
            feature = self.feature_bank[idx].astype(np.float32)
            if any(cosine_similarity(existing, feature) >= 0.995 for existing in representatives):
                continue
            representatives.append(feature)
        if not representatives:
            representatives.append(self.embedding())
        return representatives


def clamp_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return (x1, y1, x2, y2)


def compute_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    a_area = float((ax2 - ax1) * (ay2 - ay1))
    b_area = float((bx2 - bx1) * (by2 - by1))
    return inter_area / max(1e-8, (a_area + b_area - inter_area))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def calculate_pose_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float | None:
    if min(float(p1[0]), float(p2[0]), float(p3[0])) <= 0.0:
        return None
    angle = float(
        np.degrees(
            np.arctan2(float(p3[1] - p2[1]), float(p3[0] - p2[0]))
            - np.arctan2(float(p1[1] - p2[1]), float(p1[0] - p2[0]))
        )
    )
    if angle < 0.0:
        angle += 360.0
    return angle if angle <= 180.0 else 360.0 - angle


def extract_pose_angles(
    keypoints: np.ndarray | None,
    confidence_threshold: float = 0.30,
) -> dict[str, float]:
    if keypoints is None or len(keypoints) < 17:
        return {}

    joint_sets = {
        "left_arm": (5, 7, 9),
        "right_arm": (6, 8, 10),
        "left_leg": (11, 13, 15),
        "right_leg": (12, 14, 16),
    }

    def _joint(idx: int) -> np.ndarray | None:
        pt = np.asarray(keypoints[idx], dtype=np.float32)
        if pt.shape[0] < 2:
            return None
        x = float(pt[0])
        y = float(pt[1])
        conf = float(pt[2]) if pt.shape[0] >= 3 else 1.0
        if x <= 0.0 or y <= 0.0 or conf < confidence_threshold:
            return None
        return np.array([x, y], dtype=np.float32)

    def _segment_angle(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(float(b[1] - a[1]), float(b[0] - a[0]))))

    def _midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.array([(float(a[0]) + float(b[0])) / 2.0, (float(a[1]) + float(b[1])) / 2.0], dtype=np.float32)

    angles: dict[str, float] = {}
    for name, (a_idx, b_idx, c_idx) in joint_sets.items():
        p1 = _joint(a_idx)
        p2 = _joint(b_idx)
        p3 = _joint(c_idx)
        if p1 is None or p2 is None or p3 is None:
            continue
        angle = calculate_pose_angle(p1, p2, p3)
        if angle is not None:
            angles[name] = angle

    left_shoulder = _joint(5)
    right_shoulder = _joint(6)
    left_hip = _joint(11)
    right_hip = _joint(12)
    nose = _joint(0)

    if left_shoulder is not None and right_shoulder is not None:
        shoulder_center = _midpoint(left_shoulder, right_shoulder)
        shoulder_span = float(np.linalg.norm(right_shoulder - left_shoulder))
        angles["shoulder_tilt"] = _segment_angle(left_shoulder, right_shoulder)
        angles["shoulder_span"] = shoulder_span
    else:
        shoulder_center = None

    if left_hip is not None and right_hip is not None:
        hip_center = _midpoint(left_hip, right_hip)
        hip_span = float(np.linalg.norm(right_hip - left_hip))
        angles["hip_tilt"] = _segment_angle(left_hip, right_hip)
        angles["hip_span"] = hip_span
    else:
        hip_center = None

    if shoulder_center is not None and hip_center is not None:
        torso_vector = shoulder_center - hip_center
        angles["torso_tilt"] = float(np.degrees(np.arctan2(float(torso_vector[0]), float(-torso_vector[1]))))
        angles["torso_length"] = float(np.linalg.norm(torso_vector))
        angles["body_center_x"] = float((shoulder_center[0] + hip_center[0]) / 2.0)
        angles["body_center_y"] = float((shoulder_center[1] + hip_center[1]) / 2.0)
    if nose is not None and shoulder_center is not None:
        head_vector = nose - shoulder_center
        angles["head_offset_x"] = float(head_vector[0])
        angles["head_offset_y"] = float(head_vector[1])
        angles["head_tilt"] = float(np.degrees(np.arctan2(float(head_vector[0]), float(-head_vector[1]))))
    return angles


def serialize_pose_keypoints(
    keypoints: np.ndarray | None,
    confidence_threshold: float = 0.30,
) -> list[list[float]]:
    if keypoints is None:
        return []
    serialized: list[list[float]] = []
    for pt in np.asarray(keypoints, dtype=np.float32):
        if pt.shape[0] < 2:
            serialized.append([0.0, 0.0, 0.0])
            continue
        x = float(pt[0])
        y = float(pt[1])
        conf = float(pt[2]) if pt.shape[0] >= 3 else 1.0
        if x <= 0.0 or y <= 0.0 or conf < confidence_threshold:
            serialized.append([0.0, 0.0, 0.0])
        else:
            serialized.append([x, y, conf])
    return serialized


@lru_cache(maxsize=1)
def _face_cascade() -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _hsv_hist(img: np.ndarray, bins_h: int, bins_s: int) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins_h, bins_s], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten().astype(np.float32)


class _DeepReIDExtractor:
    def __init__(self) -> None:
        self.available = False
        self.device = "cpu"
        self.model = None
        self.transforms = None
        try:
            import torch
            from torchvision.models import ResNet18_Weights, resnet18
        except Exception:
            return

        try:
            weights = ResNet18_Weights.DEFAULT
            model = resnet18(weights=weights)
            model.fc = torch.nn.Identity()
            model.eval()
            device = "cuda:0" if torch.cuda.is_available() and settings.yolo_device != "cpu" else "cpu"
            model.to(device)
            self.model = model
            self.transforms = weights.transforms()
            self.device = device
            self.available = True
        except Exception:
            self.available = False
            self.model = None
            self.transforms = None

    def extract(self, crop: np.ndarray) -> np.ndarray:
        if not self.available or self.model is None or self.transforms is None or crop.size == 0:
            return np.zeros(DEEP_FEATURE_DIM, dtype=np.float32)

        try:
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor = self.transforms(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                embedding = self.model(tensor).detach().cpu().numpy().reshape(-1).astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm < 1e-8:
                return np.zeros(DEEP_FEATURE_DIM, dtype=np.float32)
            return (embedding / norm).astype(np.float32)
        except Exception:
            return np.zeros(DEEP_FEATURE_DIM, dtype=np.float32)


@lru_cache(maxsize=1)
def _deep_reid_extractor() -> _DeepReIDExtractor:
    return _DeepReIDExtractor()


def extract_appearance_feature(frame: np.ndarray, bbox: BBox) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    upper = crop[: max(1, crop.shape[0] // 2), :]
    cloth_hist = _hsv_hist(upper, bins_h=12, bins_s=12)  # 144
    body_hist = _hsv_hist(crop, bins_h=8, bins_s=8)  # 64

    box_w = float(max(1, x2 - x1))
    box_h = float(max(1, y2 - y1))
    aspect = box_w / box_h
    area_ratio = (box_w * box_h) / max(1.0, float(w * h))
    center_x = ((x1 + x2) / 2.0) / max(1.0, float(w))

    face_hist = np.zeros(64, dtype=np.float32)
    face_present = 0.0
    try:
        cascade = _face_cascade()
        if not cascade.empty():
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                face_crop = crop[fy : fy + fh, fx : fx + fw]
                if face_crop.size > 0:
                    face_hist = _hsv_hist(face_crop, bins_h=8, bins_s=8)
                    face_present = 1.0
    except Exception:
        face_hist = np.zeros(64, dtype=np.float32)
        face_present = 0.0

    # Keep feature dimensionality stable, but zero out cross-video unstable geometry.
    geometry = np.array([aspect, 0.0, 0.0, face_present], dtype=np.float32)
    handcraft_feat = np.concatenate([cloth_hist, body_hist, face_hist, geometry]).astype(np.float32)
    handcraft_norm = np.linalg.norm(handcraft_feat)
    if handcraft_norm >= 1e-8:
        handcraft_feat = handcraft_feat / handcraft_norm

    deep_feat = _deep_reid_extractor().extract(crop)
    feat = np.concatenate([handcraft_feat, deep_feat]).astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm < 1e-8:
        return feat
    return feat / norm


def association_score(track: TrackState, detection: Detection) -> float:
    if track.last_bbox is None:
        return 0.0
    iou = compute_iou(track.last_bbox, detection.bbox)
    app = cosine_similarity(track.embedding(), detection.feature)
    return 0.45 * iou + 0.55 * app


def associate_tracks(
    tracks: list[TrackState],
    detections: list[Detection],
    min_score: float = 0.35,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    candidates: list[tuple[float, int, int]] = []
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            score = association_score(track, det)
            if score >= min_score:
                candidates.append((score, ti, di))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()
    matches: list[tuple[int, int]] = []

    for _, ti, di in candidates:
        if ti in matched_tracks or di in matched_dets:
            continue
        matched_tracks.add(ti)
        matched_dets.add(di)
        matches.append((ti, di))

    unmatched_tracks = set(range(len(tracks))) - matched_tracks
    unmatched_dets = set(range(len(detections))) - matched_dets
    return matches, unmatched_tracks, unmatched_dets


class ReIDRegistry:
    def __init__(self, threshold: float = 0.88):
        self.threshold = threshold
        self._embeddings: dict[int, np.ndarray] = {}
        self._embedding_banks: dict[int, list[np.ndarray]] = {}

    def _normalize(self, vec: np.ndarray) -> np.ndarray | None:
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            return None
        return vec / norm

    def load(self, rows: Iterable[tuple[int, list[float] | None, list[list[float]] | None]]) -> None:
        for child_id, emb, emb_bank in rows:
            bank: list[np.ndarray] = []
            for item in emb_bank or []:
                vec = self._normalize(np.array(item, dtype=np.float32))
                if vec is not None:
                    bank.append(vec.astype(np.float32))
            if not bank and emb:
                vec = self._normalize(np.array(emb, dtype=np.float32))
                if vec is not None:
                    bank.append(vec.astype(np.float32))
            if not bank:
                continue
            self._embedding_banks[child_id] = bank
            merged = self._normalize(np.mean(bank, axis=0))
            self._embeddings[child_id] = (merged if merged is not None else bank[-1]).astype(np.float32)

    def match_result(self, embedding: np.ndarray, track_quality: float, margin_scale: float = 0.12) -> MatchResult:
        return self.match_track_result([embedding], track_quality=track_quality, margin_scale=margin_scale)

    def match_track_result(
        self,
        embeddings: list[np.ndarray],
        track_quality: float,
        margin_scale: float = 0.12,
    ) -> MatchResult:
        best_id: int | None = None
        best_score = -1.0
        second_best = -1.0
        best_bank_score = 0.0
        best_prototype_score = 0.0

        normalized_embeddings = [self._normalize(embedding) for embedding in embeddings]
        normalized_embeddings = [embedding.astype(np.float32) for embedding in normalized_embeddings if embedding is not None]
        if not normalized_embeddings:
            normalized_embeddings = [np.zeros(FEATURE_DIM, dtype=np.float32)]

        for child_id, bank in self._embedding_banks.items():
            pair_scores = [
                cosine_similarity(bank_vec, track_vec)
                for bank_vec in bank
                for track_vec in normalized_embeddings
            ]
            if not pair_scores:
                continue
            pair_scores.sort(reverse=True)
            bank_score = float(np.mean(pair_scores[: min(3, len(pair_scores))]))
            prototype = self._embeddings.get(child_id)
            prototype_scores = (
                [cosine_similarity(prototype, track_vec) for track_vec in normalized_embeddings]
                if prototype is not None
                else [bank_score]
            )
            prototype_score = float(np.mean(prototype_scores))
            blend = min(0.45, max(0.0, settings.reid_prototype_blend))
            score = (1.0 - blend) * bank_score + blend * prototype_score
            if score > best_score:
                second_best = best_score
                best_score = score
                best_id = child_id
                best_bank_score = bank_score
                best_prototype_score = prototype_score
            elif score > second_best:
                second_best = score

        quality_bonus = min(max(0.0, track_quality), 1.0) * settings.reid_quality_threshold_bonus
        effective_threshold = max(0.68, self.threshold - quality_bonus)

        if best_id is None or best_score < effective_threshold:
            return MatchResult(
                child_id=None,
                similarity=max(0.0, best_score),
                margin=max(0.0, best_score - second_best),
                confidence=0.0,
                is_new_child=True,
                effective_threshold=float(effective_threshold),
                bank_score=float(best_bank_score),
                prototype_score=float(best_prototype_score),
            )

        normalized_similarity = min(
            1.0,
            max(0.0, (best_score - effective_threshold) / max(1e-6, 1.0 - effective_threshold)),
        )
        margin = max(0.0, best_score - max(0.0, second_best))
        normalized_margin = min(1.0, margin / max(1e-6, margin_scale))
        confidence = float(0.60 * normalized_similarity + 0.20 * normalized_margin + 0.20 * track_quality)
        return MatchResult(
            child_id=best_id,
            similarity=float(best_score),
            margin=float(margin),
            confidence=confidence,
            is_new_child=False,
            effective_threshold=float(effective_threshold),
            bank_score=float(best_bank_score),
            prototype_score=float(best_prototype_score),
        )

    def match(self, embedding: np.ndarray) -> int | None:
        return self.match_result(embedding, track_quality=0.5).child_id

    def get_bank(self, child_id: int) -> list[list[float]]:
        return [vec.tolist() for vec in self._embedding_banks.get(child_id, [])]

    def upsert(self, child_id: int, embedding: np.ndarray, bank_size: int = 8, dedupe_threshold: float = 0.985) -> np.ndarray:
        normalized = self._normalize(embedding)
        if normalized is None:
            return self._embeddings.get(child_id, embedding)
        bank = list(self._embedding_banks.get(child_id, []))
        if not bank:
            bank = [normalized.astype(np.float32)]
        else:
            best_existing = max((cosine_similarity(vec, normalized) for vec in bank), default=0.0)
            if best_existing < dedupe_threshold:
                bank.append(normalized.astype(np.float32))
            else:
                replace_idx = max(range(len(bank)), key=lambda idx: cosine_similarity(bank[idx], normalized))
                bank[replace_idx] = ((bank[replace_idx] + normalized) / 2.0).astype(np.float32)
        if len(bank) > bank_size:
            bank = bank[-bank_size:]
        merged = np.mean(bank, axis=0)
        merged_norm = self._normalize(merged)
        if merged_norm is None:
            merged_norm = normalized
        self._embedding_banks[child_id] = [vec.astype(np.float32) for vec in bank]
        self._embeddings[child_id] = merged_norm.astype(np.float32)
        return merged_norm.astype(np.float32)
