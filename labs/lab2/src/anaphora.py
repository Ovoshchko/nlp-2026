from collections import deque

import pandas as pd
import pymorphy3


morph = pymorphy3.MorphAnalyzer()


def find_pronouns(tokens: pd.DataFrame) -> pd.DataFrame:
    personal = tokens["morph"].str.contains("Person=Third", regex=False)
    target_lemma = tokens["lemma"].str.lower().isin({"он", "она", "оно", "они", "это"})
    pronouns = tokens.loc[tokens["pos"].eq("PRON") & (personal | target_lemma)].copy()

    for feature in ["Gender", "Number", "Case"]:
        pronouns[feature.lower()] = pronouns["morph"].str.extract(
            rf"(?:^|\|){feature}=([^|]+)", expand=False,
        ).fillna("")

    return pronouns


def resolve_anaphora(tokens: pd.DataFrame, context_sentences: int = 2) -> pd.DataFrame:

    resolutions = find_pronouns(tokens).reset_index(drop=True)
    resolutions["antecedent"] = ""
    nouns = tokens.loc[tokens["pos"].isin(["NOUN", "PROPN"])].copy()

    for feature in ["Gender", "Number"]:
        nouns[feature.lower()] = nouns["morph"].str.extract(
            rf"(?:^|\|){feature}=([^|]+)", expand=False,
        ).fillna("")

    document_keys = ["split", "document_id"]
    noun_groups = dict(tuple(nouns.groupby(document_keys, sort=False)))

    for key, document in tokens.groupby(document_keys, sort=False):
        if key not in noun_groups:
            continue

        document_nouns = noun_groups[key]
        document_pronouns = resolutions.loc[
            resolutions["split"].eq(key[0])
            & resolutions["document_id"].eq(key[1])
        ]
        neighbours = {token_id: [] for token_id in document["token_id"]}
        for token in document.itertuples():
            if token.head_id in neighbours and token.head_id != token.token_id:
                neighbours[token.token_id].append(token.head_id)
                neighbours[token.head_id].append(token.token_id)

        for pronoun in document_pronouns.itertuples():
            if pronoun.lemma.lower() == "это" and (
                not pronoun.gender
                or not pronoun.number
                or pronoun.dependency not in {"obj", "iobj", "obl"}
            ):
                continue

            candidates = document_nouns.loc[
                document_nouns["sentence_id"].between(
                    pronoun.sentence_id - context_sentences, pronoun.sentence_id,
                )
                & document_nouns["token_id"].lt(pronoun.token_id)
            ].copy()
            if pronoun.number:
                candidates = candidates.loc[candidates["number"].eq(pronoun.number)]
            if pronoun.number == "Sing" and pronoun.gender:
                candidates = candidates.loc[candidates["gender"].eq(pronoun.gender)]
            if candidates.empty:
                continue

            distances = {pronoun.token_id: 0}
            queue = deque([pronoun.token_id])
            while queue:
                current = queue.popleft()
                for neighbour in neighbours[current]:
                    if neighbour not in distances:
                        distances[neighbour] = distances[current] + 1
                        queue.append(neighbour)

            role = pronoun.dependency.split(":")[0]
            candidates["sentence_gap"] = pronoun.sentence_id - candidates["sentence_id"]
            candidates["role_mismatch"] = candidates["dependency"].str.split(":").str[0].ne(role)
            candidates["tree_distance"] = candidates["token_id"].map(distances).fillna(float("inf"))
            candidates["text_distance"] = pronoun.token_id - candidates["token_id"]
            ranked = candidates.sort_values([
                "sentence_gap", "role_mismatch", "tree_distance", "text_distance",
            ])
            resolutions.at[pronoun.Index, "antecedent"] = ranked.iloc[0]["lemma"]

    return resolutions


def replace_pronouns(text: str, resolutions: pd.DataFrame) -> str:

    case_names = {
        "Nom": "nomn",
        "Gen": "gent",
        "Dat": "datv",
        "Acc": "accs",
        "Ins": "ablt",
        "Loc": "loct",
        "Voc": "voct",
    }
    number_names = {"Sing": "sing", "Plur": "plur"}
    replacements = resolutions.loc[resolutions["antecedent"].fillna("").str.strip().ne("")]
    replacements = replacements.sort_values("start_char", ascending=False)

    for row in replacements.itertuples():

        grammemes = set()
        if row.case in case_names:
            grammemes.add(case_names[row.case])
        if row.number in number_names:
            grammemes.add(number_names[row.number])

        word = morph.parse(row.antecedent)[0]
        inflected = word.inflect(grammemes) if grammemes else word
        replacement = inflected.word if inflected else row.antecedent

        if row.antecedent.isupper():
            replacement = replacement.upper()
        elif row.antecedent[:1].isupper() or row.text[:1].isupper():
            replacement = replacement[:1].upper() + replacement[1:]

        text = text[:row.start_char] + replacement + text[row.end_char:]

    return text
