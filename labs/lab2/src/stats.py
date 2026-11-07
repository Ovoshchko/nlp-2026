import pandas as pd


def count_pos(tokens: pd.DataFrame) -> pd.DataFrame:
    word_mask = (
        ~tokens["is_punct"]
        & ~tokens["is_space"]
        & ~tokens["pos"].isin(["PUNCT", "SPACE"])
    )
    words = tokens.loc[word_mask]
    counts = words["pos"].value_counts().rename_axis("pos").reset_index(name="count")

    counts["frequency"] = counts["count"] / len(words) if len(words) else 0.0
    counts["percent"] = counts["frequency"] * 100

    return counts


def compare_pos_by_class(
    tokens: pd.DataFrame,
    documents: pd.DataFrame,
    class_column: str = "label",
) -> pd.DataFrame:
    columns = [class_column, "pos", "count", "total_tokens", "n_documents", "percent"]
    document_keys = ["split", "document_id"]
    labels = documents[["split", "id", class_column]].rename(columns={"id": "document_id"})


    labels = labels.dropna(subset=[class_column])
    word_mask = (
        ~tokens["is_punct"]
        & ~tokens["is_space"]
        & ~tokens["pos"].isin(["PUNCT", "SPACE"])
    )
    words = tokens.loc[word_mask].merge(
        labels, on=document_keys, how="inner", validate="many_to_one",
    )
    if words.empty:
        return pd.DataFrame(columns=columns)

    counts = pd.crosstab(words[class_column], words["pos"]).rename_axis(columns="pos")
    total_tokens = counts.sum(axis=1)
    document_counts = words.drop_duplicates(document_keys).groupby(class_column).size()

    result = counts.stack().rename("count").reset_index()
    result["total_tokens"] = result[class_column].map(total_tokens)
    result["n_documents"] = result[class_column].map(document_counts)
    result["percent"] = result["count"] / result["total_tokens"] * 100

    return result


def top_patterns(pairs: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    pair_columns = ["pattern_type", "left", "right"]
    counts = pairs.groupby(pair_columns).size().reset_index(name="count")
    ranked = counts.sort_values(
        ["count", *pair_columns], ascending=[False, True, True, True],
    )

    return ranked.head(top_n).reset_index(drop=True)
