"""Made-up customers whose true reaction to the ad is known, for testing the whole method offline."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv

from .data import FEATURES, FLAGS, Data


def customers(rows: int, seed: int = 1, uneven: float = 0.0) -> tuple[Data, np.ndarray]:
    """Returns the data and each customer's true extra chance of visiting because of the ad.

    f0 drives visits that happen anyway. f1 drives the reaction to the ad. They are unrelated, so
    a model that looks for likely visitors is looking in the wrong place. With `uneven` above 0,
    customers who visit anyway are also more likely to be in the group that can see ads.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, len(FEATURES))).astype(np.float32)
    anyway = 0.02 + 0.25 * (x[:, 0] > 1)
    effect = np.where(x[:, 1] > 1, 0.12, 0.002)
    treatment = (rng.random(rows) < 0.85 + uneven * ((x[:, 0] > 1) - 0.16)).astype(np.int8)
    visit = (rng.random(rows) < anyway + effect * treatment).astype(np.int8)
    conversion = (visit * (rng.random(rows) < 0.06)).astype(np.int8)
    exposure = (treatment * (rng.random(rows) < 0.04 + 0.3 * visit)).astype(np.int8)
    return Data(x, treatment, conversion, visit, exposure), effect


def write(data: Data, path: Path) -> None:
    columns = {name: data.x[:, i] for i, name in enumerate(FEATURES)}
    columns |= {name: getattr(data, name) for name in FLAGS}
    path.parent.mkdir(parents=True, exist_ok=True)
    pa.csv.write_csv(pa.table(columns), path)
