from collections.abc import Iterator
from dataclasses import dataclass
from random import Random

import pandas as pd


PairKey = tuple[int, str, str]
Relation = tuple[int, str, str, str]
NO_RELATION = "NO_RELATION"


def marked_window(length: int, first_marker: int, last_marker: int, limit: int) -> tuple[int, int]:
    """Вернуть границы окна, обрезая только текст вокруг указанных маркеров."""
    budget = max(0, limit - (last_marker - first_marker + 1))
    start = max(0, first_marker - budget // 2)
    end = min(length, last_marker + 1 + budget - (first_marker - start))
    start = max(0, first_marker - (budget - (end - last_marker - 1)))
    return start, end


@dataclass(frozen=True)
class _Entity:
    entity_type: str
    start: int
    end: int


@dataclass(frozen=True)
class RelationPair:
    key: PairKey
    arg1_context: str
    arg2_context: str

    @property
    def text(self) -> str:
        return f"{self.arg1_context} {self.arg2_context}"


@dataclass
class _Document:
    text: str
    entities: dict[str, _Entity]
    labels_by_pair: dict[tuple[str, str], set[str]]


def _parse_document(text, entity_annotations, relation_annotations) -> _Document:
    entities = {}
    for annotation in entity_annotations:
        entity_id, span, _ = annotation.split("\t", 2)
        entity_type, start, end = span.split()
        entities[entity_id] = _Entity(entity_type, int(start), int(end))

    labels_by_pair: dict[tuple[str, str], set[str]] = {}
    for annotation in relation_annotations:
        _, definition = annotation.split("\t", 1)
        relation_type, arg1, arg2 = definition.split()
        first_id = arg1.split(":", 1)[1]
        second_id = arg2.split(":", 1)[1]
        if first_id == second_id or first_id not in entities or second_id not in entities:
            raise ValueError(f"Недопустимые аргументы связи: {annotation}")
        labels_by_pair.setdefault((first_id, second_id), set()).add(relation_type)

    entities = dict(sorted(entities.items(), key=lambda item: item[1].start))
    return _Document(text, entities, labels_by_pair)


def _candidate_ids(document: _Document, max_gap: int | None) -> Iterator[tuple[str, str]]:
    entities = list(document.entities.items())
    for index, (first_id, first) in enumerate(entities):
        for second_index in range(index + 1, len(entities)):
            second_id, second = entities[second_index]
            if max_gap is not None and second.start - first.end > max_gap:
                break
            yield first_id, second_id
            yield second_id, first_id


def _context(text: str, entity: _Entity, role: str, radius: int) -> str:
    left = text[max(0, entity.start - radius):entity.start]
    mention = text[entity.start:entity.end]
    right = text[entity.end:entity.end + radius]
    marked = f"{left} [{role}] {entity.entity_type} {mention} [/{role}] {right}"
    return " ".join(marked.split())


class RelationCorpus:
    """Заданные спаны, эталонные связи и генерация направленных пар RuREBus."""

    def __init__(self, documents: pd.DataFrame):
        self._documents = {
            row.id: _parse_document(row.text, row.entities, row.relations)
            for row in documents.itertuples(index=False)
        }

    @property
    def gold(self) -> set[Relation]:
        return {
            (doc_id, arg1, arg2, label)
            for doc_id, doc in self._documents.items()
            for (arg1, arg2), labels in doc.labels_by_pair.items()
            for label in labels
        }

    @property
    def full_pair_count(self) -> int:
        return sum(len(doc.entities) * (len(doc.entities) - 1) for doc in self._documents.values())

    def has_pair(self, key: PairKey) -> bool:
        doc_id, arg1, arg2 = key
        doc = self._documents.get(doc_id)
        return doc is not None and arg1 != arg2 and arg1 in doc.entities and arg2 in doc.entities

    def gold_coverage(self, max_gap: int) -> float:
        gold = self.gold
        if not gold:
            return 0.0
        covered = 0
        for doc_id, arg1, arg2, _ in gold:
            first, second = (self._documents[doc_id].entities[arg] for arg in (arg1, arg2))
            gap = max(first.start - second.end, second.start - first.end, 0)
            covered += gap <= max_gap
        return covered / len(gold)

    def iter_candidates(
        self, *, max_gap: int | None = None, context_chars: int = 80
    ) -> Iterator[RelationPair]:
        """Построить пары только из заданных сущностей; None перебирает все пары."""
        for doc_id, arg1, arg2 in self.iter_candidate_keys(max_gap=max_gap):
            yield self._make_pair(doc_id, self._documents[doc_id], arg1, arg2, context_chars)

    def iter_candidate_keys(self, *, max_gap: int | None = None) -> Iterator[PairKey]:
        for doc_id, doc in self._documents.items():
            for arg1, arg2 in _candidate_ids(doc, max_gap):
                yield doc_id, arg1, arg2

    def marked_context(self, key: PairKey, *, context_chars: int = 32) -> str:
        """Вернуть непрерывный фрагмент документа с маркированными Arg1 и Arg2."""
        doc_id, arg1, arg2 = key
        doc = self._documents[doc_id]
        events = []
        for role, entity_id in (("ARG1", arg1), ("ARG2", arg2)):
            entity = doc.entities[entity_id]
            events.extend([
                (entity.start, 1, entity_id, f"[{role}]"),
                (entity.end, 0, entity_id, f"[/{role}]"),
            ])
        events.sort()
        start = max(events[0][0] - context_chars, 0)
        end = events[-1][0] + context_chars
        chunks = []
        for offset, _, _, marker in events:
            chunks.extend((doc.text[start:offset], marker))
            start = offset
        chunks.append(doc.text[start:end])
        return " ".join(" ".join(chunks).split())

    def iter_train_examples(
        self,
        *,
        max_gap: int,
        negatives_per_positive: int = 3,
        random_state: int = 42,
        context_chars: int = 80,
    ) -> Iterator[tuple[RelationPair, tuple[str, ...]]]:
        """Взять все размеченные связи и ограниченную выборку пар без разметки."""
        rng = Random(random_state)
        for doc_id, doc in self._documents.items():
            for (arg1, arg2), labels in doc.labels_by_pair.items():
                pair = self._make_pair(doc_id, doc, arg1, arg2, context_chars)
                yield pair, tuple(sorted(labels))

            negative_pairs = [
                pair for pair in _candidate_ids(doc, max_gap) if pair not in doc.labels_by_pair
            ]
            size = min(len(negative_pairs), max(1, len(doc.labels_by_pair)) * negatives_per_positive)
            for arg1, arg2 in rng.sample(negative_pairs, size):
                pair = self._make_pair(doc_id, doc, arg1, arg2, context_chars)
                yield pair, (NO_RELATION,)

    @staticmethod
    def _make_pair(
        doc_id: int, doc: _Document, arg1: str, arg2: str, context_chars: int
    ) -> RelationPair:
        return RelationPair(
            (doc_id, arg1, arg2),
            _context(doc.text, doc.entities[arg1], "ARG1", context_chars),
            _context(doc.text, doc.entities[arg2], "ARG2", context_chars),
        )
