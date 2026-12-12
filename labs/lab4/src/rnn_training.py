from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from .benchmark import Benchmark
from .relation_data import PairKey, Relation


def relation_targets(keys, gold, relation_types):
    pair_index = {key: i for i, key in enumerate(keys)}
    type_index = {label: i for i, label in enumerate(relation_types)}
    targets = torch.zeros((len(keys), len(relation_types)), dtype=torch.float32)
    for doc_id, arg1, arg2, label in gold:
        row = pair_index.get((doc_id, arg1, arg2))
        if row is not None:
            targets[row, type_index[label]] = 1
    return targets


@dataclass
class RNNEvaluationData:
    context_ids: np.ndarray
    context_lengths: np.ndarray
    pair_rows: np.ndarray
    keys: list[PairKey]
    targets: torch.Tensor
    gold_count: int
    relation_types: tuple[str, ...]


def prepare_rnn_evaluation(corpus, relation_types, pad_contexts, *, max_gap):
    """Индексировать уникальные контексты и сопоставить кандидатов эталонным связям."""
    context_rows: dict[str, int] = {}
    pair_rows = []
    keys = []
    for pair in corpus.iter_candidates(max_gap=max_gap):
        arg1 = context_rows.setdefault(pair.arg1_context, len(context_rows))
        arg2 = context_rows.setdefault(pair.arg2_context, len(context_rows))
        pair_rows.append((arg1, arg2))
        keys.append(pair.key)
    if not keys:
        raise ValueError("Для оценки нужны пары-кандидаты")

    context_ids, context_lengths = pad_contexts(context_rows)
    gold = corpus.gold
    targets = relation_targets(keys, gold, relation_types)

    return RNNEvaluationData(
        context_ids, context_lengths, np.asarray(pair_rows), keys, targets, len(gold), tuple(relation_types)
    )


@torch.inference_mode()
def rnn_eval_logits(model, data, device, *, batch_size=512):
    """Один раз закодировать каждый контекст и собрать логиты для всех направленных пар."""
    model.eval()
    contexts = []
    for start in range(0, len(data.context_ids), batch_size):
        end = start + batch_size
        ids = torch.as_tensor(data.context_ids[start:end], device=device)
        lengths = data.context_lengths[start:end]
        contexts.append(model._encode_context(ids, lengths))
    context_vectors = torch.cat(contexts)

    logits = []
    for start in range(0, len(data.keys), batch_size):
        rows = torch.as_tensor(data.pair_rows[start:start + batch_size], device=device)
        pair_features = torch.cat((context_vectors[rows[:, 0]], context_vectors[rows[:, 1]]), dim=1)
        logits.append(model.fc(model.dropout(pair_features)).cpu())
    return torch.cat(logits)


def rnn_micro_f1(probabilities, data, threshold):
    predicted = probabilities >= threshold
    correct = np.count_nonzero(predicted & data.targets.numpy().astype(bool, copy=False))
    denominator = np.count_nonzero(predicted) + data.gold_count
    return 2 * correct / denominator if denominator else 0.0


def select_rnn_threshold(probabilities, data, thresholds):
    return max(thresholds, key=lambda threshold: rnn_micro_f1(probabilities, data, threshold))


def decode_rnn_predictions(probabilities, data, threshold) -> set[Relation]:
    return {
        (*data.keys[pair_index], data.relation_types[type_index])
        for pair_index, type_index in np.argwhere(probabilities >= threshold)
    }


def paired_rnn_forward(model, batch, device):
    arg1_ids = torch.as_tensor(batch["arg1_ids"], device=device)
    arg2_ids = torch.as_tensor(batch["arg2_ids"], device=device)
    return model(arg1_ids, batch["arg1_lengths"], arg2_ids, batch["arg2_lengths"])


def train_bigru(
    model, train_batches, train_eval, val_eval, *, device, thresholds, max_epochs, patience, learning_rate, seed,
    batch_forward=paired_rnn_forward, eval_logits=rnn_eval_logits,
):
    """Обучить модель и восстановить состояние лучшей эпохи по micro F1 на validation."""
    model.to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=learning_rate
    )
    criterion = nn.BCEWithLogitsLoss()
    history = []
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    started = perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_batches(random_state=seed + epoch):
            targets = torch.as_tensor(batch["targets"], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = batch_forward(model, batch, device)
            loss = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_logits = eval_logits(model, train_eval, device)
        val_logits = eval_logits(model, val_eval, device)
        train_probabilities = train_logits.sigmoid().numpy()
        val_probabilities = val_logits.sigmoid().numpy()
        threshold = select_rnn_threshold(val_probabilities, val_eval, thresholds)

        train_loss = criterion(train_logits, train_eval.targets).item()
        val_loss = criterion(val_logits, val_eval.targets).item()
        train_f1 = rnn_micro_f1(train_probabilities, train_eval, threshold)
        val_f1 = rnn_micro_f1(val_probabilities, val_eval, threshold)
        history.append({
            "Эпоха": epoch,
            "Train loss": train_loss,
            "Validation loss": val_loss,
            "Train micro F1": train_f1,
            "Validation micro F1": val_f1,
            "Порог": threshold,
        })
        print(
            f"Эпоха {epoch} · loss train/val {train_loss:.4f}/{val_loss:.4f}"
            f" · micro F1 train/val {train_f1:.4f}/{val_f1:.4f} · порог {threshold:g}",
            flush=True,
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            print(f"Early Stopping · лучшая эпоха {best_epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()
    return pd.DataFrame(history), best_epoch, perf_counter() - started


def train_rnn_modes(model_class, embeddings, batches, train_eval, val_eval, *, pad_id=0, **settings):
    """Обучить варианты Static и Dynamic с одинаковой инициализацией GRU."""
    runs = {}
    for mode in ("Static", "Dynamic"):
        print(f"BiGRU {mode}", flush=True)
        torch.manual_seed(settings["seed"])
        if mode == "Static":
            embedding = nn.Embedding.from_pretrained(
                torch.from_numpy(embeddings), freeze=True, padding_idx=pad_id,
            )
        else:
            embedding = nn.Embedding(*embeddings.shape, padding_idx=pad_id)
        torch.manual_seed(settings["seed"])
        model = model_class(embedding, output_dim=len(val_eval.relation_types))
        history, best_epoch, seconds = train_bigru(model, batches, train_eval, val_eval, **settings)
        runs[mode] = {"model": model, "history": history, "best_epoch": best_epoch, "seconds": seconds}
    return runs


def evaluate_rnn_modes(
    runs, val_data, test_data, test_corpus, *, device, thresholds, fasttext_seconds,
    suffix="", eval_logits=rnn_eval_logits,
):
    results = Benchmark(test_corpus, test_data.relation_types)
    for mode, run in runs.items():
        validation = eval_logits(run["model"], val_data, device).sigmoid().numpy()
        threshold = select_rnn_threshold(validation, val_data, thresholds)
        validation_f1 = rnn_micro_f1(validation, val_data, threshold)
        test = eval_logits(run["model"], test_data, device).sigmoid().numpy()
        predictions = decode_rnn_predictions(test, test_data, threshold)
        seconds = run["seconds"] + (fasttext_seconds if mode == "Static" else 0)
        run.update(predictions=predictions, benchmark_seconds=seconds)

        name = f"RNN {mode}{suffix}"
        notes = f"Эпоха {run['best_epoch']}; порог {threshold:g}; validation F1 {validation_f1:.4f}"
        results.register(name, "BiGRU", notes)
        results.record(name, predictions, seconds)
    return results.to_frame()


def plot_rnn_history(runs, title="BiGRU"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for row, (mode, run) in enumerate(runs.items()):
        history = run["history"]
        for ax, metric in zip(axes[row], ("loss", "micro F1")):
            for split in ("Train", "Validation"):
                ax.plot(history["Эпоха"], history[f"{split} {metric}"], marker="o", label=split)
            ax.axvline(run["best_epoch"], color="0.5", linestyle="--", label="Лучшая эпоха")
            ax.set(title=f"{title} · {mode} · {metric}", xlabel="Эпоха", ylabel=metric)
            ax.set_xticks(history["Эпоха"])
            ax.legend()
    return fig
