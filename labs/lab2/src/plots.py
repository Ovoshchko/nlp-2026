from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import SVG, display
from spacy import displacy


def plot_pos_distribution(
    frequencies: pd.DataFrame,
    top_n: int = 15,
    *,
    output_path: str | Path | None = None,
) -> None:
    top = frequencies.nlargest(top_n, "count").sort_values("count")
    figure, axis = plt.subplots(figsize=(9, 6))

    axis.barh(top["pos"], top["percent"], color="#3975a5")
    axis.set(
        xlabel="Доля лексических токенов, %",
        ylabel="Часть речи (UPOS)",
        title="Распределение частей речи: весь корпус RuREBus",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()

    if output_path is not None:
        figure.savefig(output_path, dpi=160, bbox_inches="tight")

    plt.show()
    plt.close(figure)


def plot_pos_by_class(
    frequencies: pd.DataFrame,
    *,
    class_column: str = "label",
    output_path: str | Path | None = None,
) -> None:
    matrix = frequencies.pivot(index=class_column, columns="pos", values="percent").fillna(0)
    pos_order = frequencies.groupby("pos")["count"].sum().sort_values(ascending=False).index
    matrix = matrix.reindex(columns=pos_order)
    document_counts = frequencies.groupby(class_column)["n_documents"].first()
    values = matrix.to_numpy()

    figure, axis = plt.subplots(figsize=(15, 6))
    picture = axis.imshow(values, aspect="auto", cmap="Blues", vmin=0)
    axis.set_xticks(range(len(matrix.columns)), matrix.columns)
    axis.set_yticks(
        range(len(matrix)),
        [f"{label} (n={document_counts[label]})" for label in matrix.index],
    )

    for row in range(len(matrix)):
        for column in range(len(matrix.columns)):
            value = values[row, column]
            color = "white" if value > values.max() * 0.55 else "black"
            axis.text(
                column, row, f"{value:.1f}",
                ha="center", va="center", fontsize=8, color=color,
            )

    axis.set_title("Части речи по тематическим классам: доля токенов внутри класса")
    figure.colorbar(picture, ax=axis, label="%")
    figure.tight_layout()

    if output_path is not None:
        figure.savefig(output_path, dpi=160, bbox_inches="tight")

    plt.show()
    plt.close(figure)


def plot_dependency_tree(
    sentence: pd.DataFrame,
    *,
    title: str = "",
    output_path: str | Path | None = None,
) -> str:

    sentence_keys = ["split", "document_id", "sentence_id"]

    ordered = sentence.sort_values("token_id")
    positions = {token_id: index for index, token_id in enumerate(ordered["token_id"])}
    words = []
    arcs = []

    for token in ordered.itertuples():
        words.append({
            "text": token.text if not token.is_space else "␤",
            "tag": token.pos,
        })

        child = positions[token.token_id]
        head = positions[token.head_id]
        if child != head:
            arcs.append({
                "start": min(child, head),
                "end": max(child, head),
                "label": token.dependency,
                "dir": "left" if child < head else "right",
            })

    svg = displacy.render(
        {"words": words, "arcs": arcs, "settings": {"lang": "ru", "direction": "ltr"}},
        style="dep",
        manual=True,
        jupyter=False,
        options={
            "compact": True,
            "distance": 105,
            "word_spacing": 35,
            "font": "DejaVu Sans",
            "bg": "#ffffff",
            "color": "#24364b",
        },
    )
    if title:
        svg = svg.replace(">", f"><title>{escape(title)}</title>", 1)
    if output_path is not None:
        Path(output_path).write_text(svg, encoding="utf-8")

    display(SVG(svg))
    return svg
