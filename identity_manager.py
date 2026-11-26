"""
identity_manager.py
Persistent Identity Manager: permanent Person IDs, embedding gallery, cosine matching, recovery.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from config import (IDENTITY_SIMILARITY_THRESHOLD, IDENTITY_MAX_EMBEDDINGS_PER_PERSON,
                    IDENTITY_REQUIRE_UNAMBIGUOUS, IDENTITY_AMBIGUITY_GAP, EMBEDDING_MIN_NORM)

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None: return -1.0
    a_norm = np.linalg.norm(a); b_norm = np.linalg.norm(b)
    if a_norm < EMBEDDING_MIN_NORM or b_norm < EMBEDDING_MIN_NORM: return -1.0
    return float(np.dot(a, b) / (a_norm * b_norm))

@dataclass
class PersonIdentity:
    person_id: str
    embeddings: List[np.ndarray] = field(default_factory=list)
    track_ids: Set[int] = field(default_factory=set)
    primary_track_id: Optional[int] = None
    def best_similarity(self, query: np.ndarray) -> float:
        if not self.embeddings: return -1.0
        return max(cosine_similarity(query, e) for e in self.embeddings)
    def add_embedding(self, embedding: np.ndarray, max_store: int) -> None:
        self.embeddings.append(embedding.copy())
        if len(self.embeddings) > max_store:
            self.embeddings.pop(0)

class PersistentIdentityManager:
    def __init__(self, similarity_threshold=IDENTITY_SIMILARITY_THRESHOLD,
                 max_embeddings_per_person=IDENTITY_MAX_EMBEDDINGS_PER_PERSON,
                 require_unambiguous=IDENTITY_REQUIRE_UNAMBIGUOUS,
                 ambiguity_gap=IDENTITY_AMBIGUITY_GAP):
        self.similarity_threshold = similarity_threshold
        self.max_embeddings_per_person = max_embeddings_per_person
        self.require_unambiguous = require_unambiguous
        self.ambiguity_gap = ambiguity_gap
        self.gallery: Dict[str, PersonIdentity] = {}
        self.track_to_person: Dict[int, str] = {}
        self._person_counter = 0
        self.assigned_this_frame: Set[str] = set()

    def new_frame(self): self.assigned_this_frame.clear()

    def get_person_id(self, track_id: int) -> Optional[str]:
        return self.track_to_person.get(track_id)

    def associate_track(self, track_id: int, person_id: str) -> None:
        self.track_to_person[track_id] = person_id
        if person_id in self.gallery:
            self.gallery[person_id].track_ids.add(track_id)
            if self.gallery[person_id].primary_track_id is None:
                self.gallery[person_id].primary_track_id = track_id
        self.assigned_this_frame.add(person_id)

    def register_person(self, embedding: Optional[np.ndarray], track_id: int) -> str:
        self._person_counter += 1
        person_id = f"P{self._person_counter:03d}"
        identity = PersonIdentity(person_id=person_id)
        if embedding is not None:
            identity.add_embedding(embedding, self.max_embeddings_per_person)
        identity.track_ids.add(track_id)
        identity.primary_track_id = track_id
        self.gallery[person_id] = identity
        self.track_to_person[track_id] = person_id
        self.assigned_this_frame.add(person_id)
        return person_id

    def match_embedding(self, query_embedding: np.ndarray,
                        exclude_person_ids: Optional[Set[str]] = None
                        ) -> Tuple[Optional[str], float, float]:
        if exclude_person_ids is None: exclude_person_ids = set()
        if query_embedding is None: return None, -1.0, -1.0
        best_person_id: Optional[str] = None
        best_sim = -1.0; second_best_sim = -1.0
        for person_id, identity in self.gallery.items():
            if person_id in exclude_person_ids: continue
            sim = identity.best_similarity(query_embedding)
            if sim > best_sim:
                second_best_sim = best_sim; best_sim = sim; best_person_id = person_id
            elif sim > second_best_sim:
                second_best_sim = sim
        if best_sim < self.similarity_threshold:
            return None, best_sim, second_best_sim
        if self.require_unambiguous and second_best_sim > -1.0:
            if (best_sim - second_best_sim) < self.ambiguity_gap:
                return None, best_sim, second_best_sim
        return best_person_id, best_sim, second_best_sim

    def update_embedding(self, person_id: str, embedding: np.ndarray) -> None:
        identity = self.gallery.get(person_id)
        if identity is None: return
        identity.add_embedding(embedding, self.max_embeddings_per_person)

    def gallery_size(self) -> int: return len(self.gallery)
    def person_ids(self) -> List[str]: return list(self.gallery.keys())