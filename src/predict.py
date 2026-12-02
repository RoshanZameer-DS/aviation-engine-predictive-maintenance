"""Score engines with a saved model.

    python src/predict.py FD001 data/raw/test_FD001.txt

The file must be in NASA C-MAPSS format (26 space-separated columns: unit, cycle, 3 settings, 21 sensors).
Prints, for every engine, the predicted flight cycles left at its LAST row and a pull / plan / healthy flag.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import COLS, RUL_CAP  # noqa: E402


def predict_file(fd: str, path: str, pull: int = 30, plan: int = 60) -> pd.DataFrame:
    bundle = joblib.load(Path(__file__).resolve().parents[1] / "models" / f"{fd}.joblib")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    F = bundle["builder"].transform(df)
    F["pred"] = np.clip(bundle["median"].predict(F[bundle["features"]]), 0, RUL_CAP)
    last = F.loc[F.groupby("unit")["cycle"].idxmax(), ["unit", "cycle", "pred"]].reset_index(drop=True)
    last["status"] = np.where(last.pred <= pull, "pull now", np.where(last.pred <= plan, "plan visit", "healthy"))
    return last.sort_values("pred").round(1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(predict_file(sys.argv[1], sys.argv[2]).to_string(index=False))
