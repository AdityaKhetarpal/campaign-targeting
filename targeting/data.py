"""Download, read and split the Criteo uplift data. The data itself is never saved in this repository."""

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv

DATASET = "criteo/criteo-uplift"
FEATURES = [f"f{i}" for i in range(12)]
FLAGS = ["treatment", "conversion", "visit", "exposure"]
# Out of ten equal parts: five to train, two to choose the best model, three for the final score.
PARTS = {"train": (0, 5), "choose": (5, 7), "test": (7, 10)}


@dataclass
class Data:
    x: np.ndarray  # customer features, float32
    treatment: np.ndarray  # 1 if the customer was in the group that could be shown ads
    conversion: np.ndarray
    visit: np.ndarray
    exposure: np.ndarray  # 1 if an ad was really shown; known only afterwards, so never a feature

    def __len__(self) -> int:
        return len(self.treatment)

    def take(self, rows: np.ndarray) -> "Data":
        return Data(self.x[rows], *(getattr(self, name)[rows] for name in FLAGS))


def download(folder: Path) -> Path:
    """Fetch the CSV file from Hugging Face, unless it is already there."""
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET}", timeout=60) as reply:
        info = json.load(reply)
    names = [f["rfilename"] for f in info["siblings"] if f["rfilename"].endswith((".csv", ".csv.gz"))]
    if len(names) != 1:
        raise SystemExit(f"Expected one CSV file in {DATASET}, found {names}")
    path = folder / Path(names[0]).name
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{info['sha']}/{names[0]}"
    urllib.request.urlretrieve(url, unfinished)
    unfinished.rename(path)
    return path


def read(path: Path) -> Data:
    types = {name: pa.float32() for name in FEATURES} | {name: pa.int8() for name in FLAGS}
    table = pa.csv.read_csv(path, convert_options=pa.csv.ConvertOptions(column_types=types))
    missing = set(types) - set(table.column_names)
    if missing:
        raise SystemExit(f"{path} has no column named {', '.join(sorted(missing))}")
    if any(table[name].null_count for name in types):
        raise SystemExit(f"{path} has empty values")
    x = np.empty((table.num_rows, len(FEATURES)), dtype=np.float32)
    for i, name in enumerate(FEATURES):
        x[:, i] = table[name].to_numpy()
    flags = [table[name].to_numpy() for name in FLAGS]
    for name, values in zip(FLAGS, flags, strict=True):
        if not np.isin(np.unique(values), (0, 1)).all():
            raise SystemExit(f"Column {name} should hold only 0 and 1")
    return Data(x, *flags)


def fingerprint(x: np.ndarray) -> np.ndarray:
    """One number per row that depends only on the row's features."""
    bits = np.ascontiguousarray(x + np.float32(0)).view(np.uint32)  # adding 0 turns -0.0 into 0.0
    h = np.full(len(x), 14695981039346656037, dtype=np.uint64)
    for i in range(bits.shape[1]):
        h = (h ^ bits[:, i]) * np.uint64(1099511628211)
        h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    return h ^ (h >> np.uint64(32))


def split(data: Data) -> dict[str, np.ndarray]:
    """Row numbers of each part. Rows with identical features always land in the same part.

    Many rows are exact copies of each other. Splitting row by row would put copies of the same
    customer in both the training and the test part, which would flatter the models.
    """
    tenth = fingerprint(data.x) % np.uint64(10)
    return {name: np.flatnonzero((tenth >= low) & (tenth < high)) for name, (low, high) in PARTS.items()}
