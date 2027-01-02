"""Greedy 1-to-1 matching of detected frame faces to project ``PersonRecord``s."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from app.core.models import PersonRecord
from app.engine.contracts import DetectedFaceData
from app.engine.helpers.embedding import cosine_similarity


def _bbox_area(face: DetectedFaceData) -> float:
    """Return non-negative bounding-box area for back-to-front or prominence sorting."""
    x1, y1, x2, y2 = (float(v) for v in face.bbox_xyxy[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def match_faces_to_persons(
    faces: Sequence[DetectedFaceData],
    persons: Sequence[PersonRecord],
    person_target_embeddings: Mapping[str, Sequence[np.ndarray]],
) -> None:
    """Populate ``matched_person_id`` and ``matched_similarity`` on ``faces`` in place."""
    for face in faces:
        face.matched_person_id = None
        face.matched_similarity = 0.0

    enabled_persons = [person for person in persons if person.enabled]
    if not faces or not enabled_persons:
        return

    matched_face_indices: set[int] = set()
    matched_person_ids: set[str] = set()

    # Pass 1: Identity matching against enrolled target face embeddings.
    candidate_pairs: list[tuple[float, int, str]] = []
    for face_idx, face in enumerate(faces):
        if face.embedding is None or face.embedding.size == 0:
            continue
        for person in enabled_persons:
            target_embs = person_target_embeddings.get(person.id)
            if not target_embs:
                continue
            best_sim = max(
                cosine_similarity(face.embedding, ref_emb) for ref_emb in target_embs
            )
            if best_sim >= float(person.match_threshold):
                candidate_pairs.append((best_sim, face_idx, person.id))

    candidate_pairs.sort(key=lambda item: item[0], reverse=True)
    for similarity, face_idx, person_id in candidate_pairs:
        if face_idx in matched_face_indices or person_id in matched_person_ids:
            continue
        faces[face_idx].matched_person_id = person_id
        faces[face_idx].matched_similarity = similarity
        matched_face_indices.add(face_idx)
        matched_person_ids.add(person_id)

    # Pass 2: Fallback "Match Any Face" for Persons with no enrolled targets (or opted in).
    fallback_persons: list[PersonRecord] = []
    for person in enabled_persons:
        if person.id in matched_person_ids:
            continue
        has_targets = bool(person_target_embeddings.get(person.id))
        explicit_any = person.source_identity.get("match_any_face")
        if explicit_any is True or (explicit_any is None and not has_targets):
            fallback_persons.append(person)

    if not fallback_persons:
        return

    remaining_face_indices = sorted(
        (idx for idx in range(len(faces)) if idx not in matched_face_indices),
        key=lambda idx: _bbox_area(faces[idx]),
        reverse=True,
    )
    for person, face_idx in zip(fallback_persons, remaining_face_indices):
        faces[face_idx].matched_person_id = person.id
        faces[face_idx].matched_similarity = 1.0
        matched_face_indices.add(face_idx)
        matched_person_ids.add(person.id)
