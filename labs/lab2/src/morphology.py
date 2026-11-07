import pandas as pd
import spacy
from spacy.language import Language


def load_analyzer() -> Language:
    return spacy.load("ru_core_news_sm", disable=["ner"])


def annotate_corpus(
    df: pd.DataFrame,
    column_name: str,
    analyzer: Language,
    *,
    batch_size: int = 8,
    n_process: int = 1,
) -> pd.DataFrame:
    columns = [
        "split", "document_id", "sentence_id", "token_id", "text", "lemma",
        "pos", "morph", "head_id", "dependency", "start_char", "end_char",
        "sentence_start", "sentence_end", "is_punct", "is_space",
    ]

    splits = df["split"] if "split" in df else pd.Series("corpus", index=df.index)
    document_keys = pd.DataFrame({"split": splits, "id": df["id"]})

    parsed_documents = analyzer.pipe(
        df[column_name], batch_size=batch_size, n_process=n_process,
    )
    rows = []

    for (split, document_id), document in zip(
        document_keys.itertuples(index=False, name=None), parsed_documents,
    ):
        for sentence_id, sentence in enumerate(document.sents):
            for token in sentence:
                rows.append({
                    "split": split,
                    "document_id": document_id,
                    "sentence_id": sentence_id,
                    "token_id": token.i,
                    "text": token.text,
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "morph": str(token.morph),
                    "head_id": token.head.i,
                    "dependency": token.dep_,
                    "start_char": token.idx,
                    "end_char": token.idx + len(token),
                    "sentence_start": sentence.start_char,
                    "sentence_end": sentence.end_char,
                    "is_punct": token.is_punct,
                    "is_space": token.is_space,
                })

    return pd.DataFrame(rows, columns=columns)
