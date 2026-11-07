from pathlib import Path

import pandas as pd


def load_dataset(split: str = "train") -> pd.DataFrame:

    data_dir = Path(__file__).resolve().parent.parent / "data"
    return pd.read_json(data_dir / f"{split}_labeled.jsonl", lines=True)
