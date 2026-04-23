from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from ..models import Child, DailyScore, HighlightClip, Observation
from .tracking import cosine_similarity


@dataclass
class ChildMergeAction:
    kept_child_id: int
    kept_child_code: str
    merged_child_id: int
    merged_child_code: str
    similarity: float
    moved_observations: int
    moved_scores: int
    moved_highlights: int

    def to_dict(self) -> dict:
        return {
            "kept_child_id": self.kept_child_id,
            "kept_child_code": self.kept_child_code,
            "merged_child_id": self.merged_child_id,
            "merged_child_code": self.merged_child_code,
            "similarity": round(self.similarity, 4),
            "moved_observations": self.moved_observations,
            "moved_scores": self.moved_scores,
            "moved_highlights": self.moved_highlights,
        }


@dataclass
class ReconcileChildrenResult:
    merged_count: int
    remaining_children: int
    actions: list[ChildMergeAction]

    def to_dict(self) -> dict:
        return {
            "merged_count": self.merged_count,
            "remaining_children": self.remaining_children,
            "actions": [action.to_dict() for action in self.actions],
        }


def _normalize_embedding(values: list[float] | None) -> np.ndarray | None:
    if not values:
        return None
    vec = np.array(values, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return None
    return (vec / norm).astype(np.float32)


def _merge_embedding_bank(primary: Child, secondary: Child, max_bank_size: int = 12) -> list[list[float]]:
    bank: list[np.ndarray] = []
    for item in (primary.embedding_bank or []):
        vec = _normalize_embedding(item)
        if vec is not None:
            bank.append(vec)
    for item in (secondary.embedding_bank or []):
        vec = _normalize_embedding(item)
        if vec is not None:
            bank.append(vec)
    if not bank:
        for child in (primary, secondary):
            vec = _normalize_embedding(child.embedding)
            if vec is not None:
                bank.append(vec)
    deduped: list[np.ndarray] = []
    for vec in bank:
        if any(cosine_similarity(existing, vec) >= 0.995 for existing in deduped):
            continue
        deduped.append(vec)
    return [vec.tolist() for vec in deduped[-max_bank_size:]]


def reconcile_children(db: Session, similarity_threshold: float = 0.90) -> ReconcileChildrenResult:
    children = db.query(Child).order_by(Child.id.asc()).all()
    actions: list[ChildMergeAction] = []

    while True:
        active_children = [child for child in children if child.id is not None]
        best_pair: tuple[Child, Child, float] | None = None
        for idx, left in enumerate(active_children):
            left_emb = _normalize_embedding(left.embedding)
            if left_emb is None:
                continue
            for right in active_children[idx + 1 :]:
                right_emb = _normalize_embedding(right.embedding)
                if right_emb is None:
                    continue
                similarity = cosine_similarity(left_emb, right_emb)
                if similarity < similarity_threshold:
                    continue
                if best_pair is None or similarity > best_pair[2]:
                    best_pair = (left, right, similarity)

        if best_pair is None:
            break

        left, right, similarity = best_pair
        left_obs = db.query(Observation).filter(Observation.child_id == left.id).count()
        right_obs = db.query(Observation).filter(Observation.child_id == right.id).count()
        keep = left if left_obs >= right_obs else right
        merge = right if keep.id == left.id else left

        moved_observations = (
            db.query(Observation)
            .filter(Observation.child_id == merge.id)
            .update({Observation.child_id: keep.id}, synchronize_session=False)
        )

        moved_scores = 0
        merge_scores = db.query(DailyScore).filter(DailyScore.child_id == merge.id).all()
        for score in merge_scores:
            existing = (
                db.query(DailyScore)
                .filter(DailyScore.child_id == keep.id, DailyScore.score_date == score.score_date)
                .one_or_none()
            )
            if existing is None:
                score.child_id = keep.id
                moved_scores += 1
            else:
                db.delete(score)

        moved_highlights = 0
        merge_highlights = db.query(HighlightClip).filter(HighlightClip.child_id == merge.id).all()
        for highlight in merge_highlights:
            existing = (
                db.query(HighlightClip)
                .filter(HighlightClip.child_id == keep.id, HighlightClip.score_date == highlight.score_date)
                .one_or_none()
            )
            if existing is None:
                highlight.child_id = keep.id
                moved_highlights += 1
            else:
                db.delete(highlight)

        keep.embedding_bank = _merge_embedding_bank(keep, merge)
        merged_bank = [_normalize_embedding(item) for item in (keep.embedding_bank or [])]
        merged_bank = [item for item in merged_bank if item is not None]
        if merged_bank:
            merged_embedding = np.mean(merged_bank, axis=0)
            merged_norm = np.linalg.norm(merged_embedding)
            if merged_norm >= 1e-8:
                keep.embedding = (merged_embedding / merged_norm).tolist()

        action = ChildMergeAction(
            kept_child_id=keep.id,
            kept_child_code=keep.code,
            merged_child_id=merge.id,
            merged_child_code=merge.code,
            similarity=similarity,
            moved_observations=moved_observations,
            moved_scores=moved_scores,
            moved_highlights=moved_highlights,
        )
        actions.append(action)
        db.delete(merge)
        db.flush()
        children = db.query(Child).order_by(Child.id.asc()).all()

    db.commit()
    remaining_children = db.query(Child).count()
    return ReconcileChildrenResult(
        merged_count=len(actions),
        remaining_children=remaining_children,
        actions=actions,
    )
