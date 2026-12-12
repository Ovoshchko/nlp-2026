from collections import Counter
from collections.abc import Iterable
from math import isfinite

import pandas as pd

from .relation_data import Relation, RelationCorpus


_COLUMNS = [
    "Модель",
    "Векторизация / Архитектура",
    "Разметка / Особенности",
    "Precision (micro)",
    "Recall (micro)",
    "F1-Score (micro)",
    "F1-Score (macro)",
    "Время обучения, с",
]


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


class Benchmark:
    """Сводная таблица извлечения отношений на одной тестовой выборке."""

    def __init__(self, test: RelationCorpus, relation_types: Iterable[str]):
        self._test = test
        self._gold = test.gold
        self._relation_types = set(relation_types)
        self._support = Counter(label for _, _, _, label in self._gold)
        if not self._support or not self._support.keys() <= self._relation_types:
            raise ValueError("Эталон пуст или содержит неизвестные типы связей")
        self._rows: dict[str, dict] = {}

    def register(self, model: str, architecture: str, notes: str = "") -> None:
        if model in self._rows:
            raise ValueError(f"Модель уже зарегистрирована: {model}")
        self._rows[model] = {
            "Векторизация / Архитектура": architecture,
            "Разметка / Особенности": notes,
        }

    def record(self, model: str, predictions: Iterable[Relation], train_seconds: float) -> None:
        """Сохранить результат по кортежам (document_id, arg1_id, arg2_id, relation_type)."""
        row = self._rows[model]
        if not isfinite(train_seconds) or train_seconds < 0:
            raise ValueError("Время обучения должно быть конечным и неотрицательным")

        predicted = set(predictions)
        for doc_id, arg1, arg2, label in predicted:
            if label not in self._relation_types or not self._test.has_pair((doc_id, arg1, arg2)):
                raise ValueError(f"Недопустимая связь: {(doc_id, arg1, arg2, label)}")

        correct = predicted & self._gold
        predicted_counts = Counter(label for _, _, _, label in predicted)
        correct_counts = Counter(label for _, _, _, label in correct)
        macro_f1 = sum(
            _ratio(2 * correct_counts[label], support + predicted_counts[label])
            for label, support in self._support.items()
        ) / len(self._support)
        row.update({
            "Precision (micro)": _ratio(len(correct), len(predicted)),
            "Recall (micro)": _ratio(len(correct), len(self._gold)),
            "F1-Score (micro)": _ratio(2 * len(correct), len(predicted) + len(self._gold)),
            "F1-Score (macro)": macro_f1,
            "Время обучения, с": train_seconds,
        })

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"Модель": model, **row} for model, row in self._rows.items()],
            columns=_COLUMNS,
        )
