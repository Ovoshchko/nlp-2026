import pandas as pd


def select_sentences(
    tokens: pd.DataFrame,
    n: int = 10,
    min_words: int = 10,
    max_words: int = 25,
    random_state: int = 42,
) -> pd.DataFrame:

    candidates = []
    sentence_keys = ["split", "document_id", "sentence_id"]

    for (split, document_id, sentence_id), sentence in tokens.groupby(sentence_keys, sort=False):
        sentence = sentence.sort_values("token_id")
        words = sentence.loc[~sentence["is_space"] & ~sentence["is_punct"]]
        if not min_words <= len(words) <= max_words:
            continue

        visible = sentence.loc[~sentence["is_space"]]
        first_token = visible.iloc[0]
        last_token = visible.iloc[-1]
        inside_sentence = sentence["token_id"].between(first_token.token_id, last_token.token_id)
        internal_spaces = sentence.loc[sentence["is_space"] & inside_sentence, "text"]
        if internal_spaces.str.contains(r"[\r\n]", regex=True).any():
            continue

        roots = sentence.loc[sentence["token_id"].eq(sentence["head_id"])]
        if len(roots) != 1 or roots.iloc[0]["pos"] not in {"VERB", "AUX"}:
            continue
        if last_token.text not in {".", "!", "?"}:
            continue

        words_text = visible["text"].tolist()
        unbalanced = (
            words_text.count("(") != words_text.count(")")
            or words_text.count("«") != words_text.count("»")
            or words_text.count('"') % 2 != 0
        )
        if unbalanced:
            continue
        if not set(sentence["head_id"]).issubset(set(sentence["token_id"])):
            continue

        candidates.append({
            "split": split,
            "document_id": document_id,
            "sentence_id": sentence_id,
            "n_words": len(words),
            "start_char": int(first_token.sentence_start),
            "end_char": int(first_token.sentence_end),
            "text": " ".join(visible["text"]),
            "tokens": sentence,
        })

    selected = pd.DataFrame(candidates)

    selected = selected.drop_duplicates("text").sample(frac=1, random_state=random_state)
    selected = selected.drop_duplicates(["split", "document_id"])

    return selected.head(n).reset_index(drop=True)


def extract_sentence_patterns(sentence: pd.DataFrame) -> pd.DataFrame:
    tokens_by_id = {token.token_id: token for token in sentence.itertuples()}
    rows = []

    for noun in tokens_by_id.values():
        if noun.pos not in {"NOUN", "PROPN"} or not any(char.isalpha() for char in noun.text):
            continue

        head = noun
        while head.dependency == "conj" and head.head_id in tokens_by_id:
            head = tokens_by_id[head.head_id]

        verb = tokens_by_id.get(head.head_id)
        if verb is None or verb.pos not in {"VERB", "AUX"}:
            continue

        if head.dependency in {"nsubj", "nsubj:pass"}:
            kind, left, right = "subject_action", noun, verb
        elif head.dependency in {"obj", "iobj"}:
            kind, left, right = "action_object", verb, noun
        else:
            continue

        has_negation = any(
            word.head_id == verb.token_id and word.lemma.lower() == "не"
            for word in tokens_by_id.values()
        )
        action = ("не " if has_negation else "") + verb.lemma.lower()

        rows.append({
            "pattern_type": kind,
            "left": noun.lemma.lower() if kind == "subject_action" else action,
            "right": action if kind == "subject_action" else noun.lemma.lower(),
            "left_text": left.text,
            "right_text": right.text,
            "split": noun.split,
            "document_id": noun.document_id,
            "sentence_id": noun.sentence_id,
            "left_id": left.token_id,
            "right_id": right.token_id,
        })

    return pd.DataFrame(rows, columns=[
        "pattern_type", "left", "right", "left_text", "right_text",
        "split", "document_id", "sentence_id", "left_id", "right_id",
    ])


def extract_corpus_patterns(tokens: pd.DataFrame) -> pd.DataFrame:
    sentences = tokens.groupby(["split", "document_id", "sentence_id"], sort=False)
    frames = [extract_sentence_patterns(sentence) for _, sentence in sentences]
    if not frames:
        return extract_sentence_patterns(tokens)

    return pd.concat(frames, ignore_index=True)
