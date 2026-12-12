from itertools import batched
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import SVC

from .benchmark import Benchmark
from .relation_data import NO_RELATION
from .thresholds import PROBABILITY_THRESHOLDS, decode_relations, select_threshold


def svm_subset(targets, random_state):
    """Сохранить редкие типы при ограничении размера обучающей матрицы ядра."""
    rng = np.random.default_rng(random_state)
    positives = set()
    for column in targets.T:
        rows = np.flatnonzero(column)
        positives.update(rng.choice(rows, min(len(rows), 160), replace=False))
    negatives = np.flatnonzero(~targets.any(axis=1))
    sample = rng.choice(negatives, min(len(negatives), len(positives)), replace=False)
    return np.asarray(sorted(positives.union(sample)))


def fit_classical(train_corpus, examples, relation_types, *, random_state):
    started = perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    features = vectorizer.fit_transform(train_corpus.marked_context(pair.key) for pair, _ in examples)
    labels = MultiLabelBinarizer(classes=relation_types).fit_transform(
        [label for label in labels if label != NO_RELATION] for _, labels in examples
    )
    feature_seconds = perf_counter() - started

    models = {
        "ComplementNB": OneVsRestClassifier(ComplementNB()),
        "Логистическая регрессия": OneVsRestClassifier(
            LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "RBF SVM": OneVsRestClassifier(SVC(kernel="precomputed", class_weight="balanced")),
    }
    subset = svm_subset(labels, random_state)
    svm_features = features[subset]
    variance = svm_features.multiply(svm_features).mean() - svm_features.mean() ** 2
    gamma = 1 / (svm_features.shape[1] * variance) if variance > 0 else 1.0

    fit_times = {}
    for name, model in models.items():
        started = perf_counter()
        if name == "RBF SVM":
            model.fit(rbf_kernel(svm_features, gamma=gamma), labels[subset])
        else:
            model.fit(features, labels)
        fit_times[name] = feature_seconds + perf_counter() - started
    return vectorizer, models, (svm_features, gamma), fit_times


def classical_scores(corpus, max_gap, vectorizer, models, svm_data):
    svm_features, gamma = svm_data
    keys = list(corpus.iter_candidate_keys(max_gap=max_gap))
    scores = {name: [] for name in models}
    for batch_keys in batched(keys, 512):
        features = vectorizer.transform(corpus.marked_context(key) for key in batch_keys)
        for name, model in models.items():
            if name == "RBF SVM":
                kernel = rbf_kernel(features, svm_features, gamma=gamma)
                scores[name].append(model.decision_function(kernel))
            else:
                scores[name].append(model.predict_proba(features))
    return keys, {name: np.vstack(parts) for name, parts in scores.items()}


def evaluate_classical(train, val, test, examples, relation_types, *, max_gap, random_state):
    vectorizer, models, svm_data, fit_times = fit_classical(
        train, examples, relation_types, random_state=random_state,
    )
    val_keys, val_scores = classical_scores(val, max_gap, vectorizer, models, svm_data)
    test_keys, test_scores = classical_scores(test, max_gap, vectorizer, models, svm_data)
    benchmark = Benchmark(test, relation_types)
    for name in fit_times:
        thresholds = (
            (-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25)
            if name == "RBF SVM" else (*PROBABILITY_THRESHOLDS, 0.98, 0.99, 0.995, 0.999)
        )
        threshold, _ = select_threshold(val_keys, val_scores[name], val, relation_types, thresholds)
        train_count = svm_data[0].shape[0] if name == "RBF SVM" else len(examples)
        benchmark.register(name, "TF-IDF униграмм и биграмм", f"Train: {train_count:,}; порог {threshold:g}")
        predictions = decode_relations(test_keys, test_scores[name], relation_types, threshold)
        benchmark.record(name, predictions, fit_times[name])
    return benchmark.to_frame()
