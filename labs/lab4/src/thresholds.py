import numpy as np


PROBABILITY_THRESHOLDS = (0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def select_threshold(keys, scores, corpus, relation_types, thresholds=PROBABILITY_THRESHOLDS):
    """Выбрать порог по micro F1 на полном эталоне validation."""
    gold = corpus.gold
    rows = {key: i for i, key in enumerate(keys)}
    columns = {label: i for i, label in enumerate(relation_types)}
    targets = np.zeros(scores.shape, dtype=bool)
    for doc_id, arg1, arg2, label in gold:
        row = rows.get((doc_id, arg1, arg2))
        if row is not None:
            targets[row, columns[label]] = True

    def micro_f1(threshold):
        predicted = scores >= threshold
        correct = np.count_nonzero(predicted & targets)
        denominator = predicted.sum() + len(gold)
        return 2 * correct / denominator if denominator else 0.0

    threshold = max(thresholds, key=micro_f1)
    return threshold, micro_f1(threshold)


def decode_relations(keys, scores, relation_types, threshold):
    return {
        (*keys[row], relation_types[column])
        for row, column in np.argwhere(scores >= threshold)
    }
