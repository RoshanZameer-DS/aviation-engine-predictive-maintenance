"""Load the NASA C-MAPSS turbofan files and attach remaining-useful-life (RUL) labels."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SENSORS = [f"s{i}" for i in range(1, 22)]
OPS = ["op1", "op2", "op3"]
COLS = ["unit", "cycle"] + OPS + SENSORS
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
# What each subset simulates (from NASA's readme): operating conditions x fault modes.
SUBSET_INFO = {
    "FD001": "1 operating condition, 1 fault mode (HPC degradation)",
    "FD002": "6 operating conditions, 1 fault mode (HPC degradation)",
    "FD003": "1 operating condition, 2 fault modes (HPC + fan degradation)",
    "FD004": "6 operating conditions, 2 fault modes (HPC + fan degradation)",
}
RUL_CAP = 125  # standard piece-wise cap: early in life the engine is "healthy", exact RUL is unknowable


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)


def load_subset(fd: str, raw_dir: Path = RAW):
    """Return (train, test, test_rul). test_rul = true remaining cycles at each test engine's LAST row."""
    train = _read(raw_dir / f"train_{fd}.txt")
    test = _read(raw_dir / f"test_{fd}.txt")
    rul = pd.read_csv(raw_dir / f"RUL_{fd}.txt", header=None, names=["rul"])
    rul.index = sorted(test["unit"].unique())
    return train, test, rul["rul"]


def add_rul(train: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Train engines run to failure: true RUL at a cycle = (last cycle) - (this cycle)."""
    df = train.copy()
    df["life"] = df.groupby("unit")["cycle"].transform("max")
    df["rul_raw"] = df["life"] - df["cycle"]
    df["rul"] = df["rul_raw"].clip(upper=cap)
    return df
