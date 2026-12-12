import re
from dataclasses import dataclass
from itertools import batched

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .relation_data import PairKey, marked_window
from .rnn_training import relation_targets


ENTITY_START = "[ENTITY]"
ENTITY_END = "[/ENTITY]"
_ROLE_MARKERS = ("[ARG1]", "[ARG2]", "[/ARG1]", "[/ARG2]")
_MARKER_PATTERN = re.compile(r"(\[/?ARG[12]\])")


def encode_context(text, tokenize, word_to_id, *, max_tokens):
    """Сохранить общий фрагмент между сущностями и позиции Arg1 и Arg2."""
    ids = []
    marker_positions = {}
    for chunk in _MARKER_PATTERN.split(text):
        if chunk in _ROLE_MARKERS:
            marker_positions[chunk] = len(ids)
            marker = ENTITY_END if chunk.startswith("[/") else ENTITY_START
            ids.append(word_to_id[marker])
        else:
            ids.extend(word_to_id.get(word, word_to_id["[UNK]"]) for word in tokenize(chunk))

    first = min(marker_positions.values())
    last = max(marker_positions.values())
    start, end = marked_window(len(ids), first, last, max_tokens)
    positions = (marker_positions["[ARG1]"] - start, marker_positions["[ARG2]"] - start)
    return tuple(ids[start:end]), positions


@dataclass
class GRUData:
    sequences: list[tuple[int, ...]]
    positions: np.ndarray
    sequence_rows: np.ndarray
    swap_roles: np.ndarray
    keys: list[PairKey]
    targets: torch.Tensor
    gold_count: int
    relation_types: tuple[str, ...]


def prepare_data(corpus, keys, encode_context, relation_types):
    sequences = []
    marker_positions = []
    sequence_rows = []
    swap_roles = []
    pair_keys = list(keys)
    contexts = {}

    for doc_id, arg1, arg2 in pair_keys:
        canonical_pair = (doc_id, *sorted((arg1, arg2)))
        if canonical_pair not in contexts:
            ids, positions = encode_context(corpus.marked_context(canonical_pair))
            first_role = 1 if positions[0] < positions[1] else 2
            contexts[canonical_pair] = len(sequences), canonical_pair[first_role]
            sequences.append(ids)
            marker_positions.append(sorted(positions))
        row, left_entity = contexts[canonical_pair]
        sequence_rows.append(row)
        swap_roles.append(int(arg1 != left_entity))

    gold = corpus.gold
    targets = relation_targets(pair_keys, gold, relation_types)

    return GRUData(
        sequences, np.asarray(marker_positions), np.asarray(sequence_rows), np.asarray(swap_roles),
        pair_keys, targets, len(gold), tuple(relation_types),
    )


def _pad(sequences):
    lengths = np.array([len(seq) for seq in sequences], dtype=np.int64)
    ids = np.zeros((len(lengths), lengths.max()), dtype=np.int64)
    for index, seq in enumerate(sequences):
        ids[index, :len(seq)] = seq
    return ids, lengths


def train_batches(data, *, batch_size, random_state):
    order = np.random.default_rng(random_state).permutation(len(data.keys))
    for batch_indices in batched(order, batch_size):
        indices = np.asarray(batch_indices)
        rows = data.sequence_rows[indices]
        ids, lengths = _pad([data.sequences[row] for row in rows])
        positions = data.positions[rows]
        arg_positions = np.where(data.swap_roles[indices, None], positions[:, ::-1], positions)
        yield {"ids": ids, "lengths": lengths, "positions": arg_positions, "targets": data.targets[indices]}


class GRU(nn.Module):
    """Общий контекст и отдельные состояния для двух ролей одной пары."""

    def __init__(self, embedding, *, hidden_dim=128, output_dim=11, dropout=0.2):
        super().__init__()
        self.embedding = embedding
        self.gru = nn.GRU(embedding.embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, output_dim)

    def encode_entities(self, ids, lengths, positions):
        lengths = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
        packed = pack_padded_sequence(self.embedding(ids), lengths, batch_first=True, enforce_sorted=False)
        packed_states, _ = self.gru(packed)
        states, _ = pad_packed_sequence(packed_states, batch_first=True)
        rows = torch.arange(ids.shape[0], device=ids.device)[:, None]
        return states[rows, positions]

    def classify(self, entity_states):
        return self.fc(self.dropout(entity_states.flatten(1)))

    def forward(self, ids, lengths, positions):
        return self.classify(self.encode_entities(ids, lengths, positions))


def forward_batch(model, batch, device):
    return model(
        torch.as_tensor(batch["ids"], device=device),
        batch["lengths"],
        torch.as_tensor(batch["positions"].copy(), device=device),
    )


@torch.inference_mode()
def predict_logits(model, data, device, *, batch_size=512):
    """Закодировать общий фрагмент один раз и оценить обе ориентации пары."""
    model.eval()
    logits = []
    order = sorted(range(len(data.sequences)), key=lambda row: len(data.sequences[row]))
    for rows in batched(order, batch_size):
        ids, lengths = _pad([data.sequences[row] for row in rows])
        positions = torch.as_tensor(data.positions[list(rows)], device=device)
        states = model.encode_entities(torch.as_tensor(ids, device=device), lengths, positions)
        values = torch.stack((model.classify(states), model.classify(states.flip(1))), dim=1)
        logits.append(values.cpu())
    sorted_logits = torch.cat(logits)
    inverse_order = np.argsort(order)
    return sorted_logits[inverse_order[data.sequence_rows], data.swap_roles]
