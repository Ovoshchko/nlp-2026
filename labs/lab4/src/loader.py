import re
from itertools import combinations, product
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


RUREBUS_DIR = Path(__file__).resolve().parents[2] / "lab1" / "data" / "rurebus"


def load_relation_types() -> tuple[str, ...]:
    return tuple((RUREBUS_DIR / "rel_types.txt").read_text(encoding="utf-8").split())


def load_dataset(split: str = "train") -> pd.DataFrame:
    if split not in {"train", "test"}:
        raise ValueError(f"Неизвестная выборка: {split}")

    documents = pd.read_json(RUREBUS_DIR / "data" / f"{split}.jsonl", lines=True)
    if documents["id"].isna().any() or not documents["id"].is_unique:
        raise ValueError(f"В {split} отсутствуют или повторяются идентификаторы")
    has_text = documents["text"].map(lambda text: isinstance(text, str) and bool(text.strip()))
    if not has_text.all():
        raise ValueError(f"Обнаружены записи без текста в {split}")

    return documents


def _word_shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[^\W_]+", text.casefold())
    if not words:
        return set()
    width = min(5, len(words))
    return {tuple(words[start:start + width]) for start in range(len(words) - width + 1)}


def find_text_overlaps(
    documents: pd.DataFrame,
    other: pd.DataFrame | None = None,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Найти пары с большой долей общих пятисловных фрагментов в меньшем наборе."""
    first = [(row.id, _word_shingles(row.text)) for row in documents.itertuples()]
    if other is None:
        pairs = combinations(first, 2)
    else:
        second = [(row.id, _word_shingles(row.text)) for row in other.itertuples()]
        pairs = product(first, second)

    matches = []
    for (first_id, first_words), (second_id, second_words) in pairs:
        total = min(len(first_words), len(second_words))
        if total:
            overlap = len(first_words & second_words) / total
            if overlap >= threshold:
                matches.append((first_id, second_id, overlap))

    return pd.DataFrame(matches, columns=["first_id", "second_id", "overlap"])


def split_for_validation(
    documents: pd.DataFrame, *, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Выделить около 20% групп документов для валидации."""
    groups = documents.set_index("id").index.to_series()
    for pair in find_text_overlaps(documents).itertuples(index=False):
        groups.loc[groups.eq(groups.at[pair.second_id])] = groups.at[pair.first_id]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_idx, val_idx = next(splitter.split(documents, groups=groups.to_numpy()))
    train = documents.iloc[train_idx].reset_index(drop=True)
    val = documents.iloc[val_idx].reset_index(drop=True)
    return train, val
