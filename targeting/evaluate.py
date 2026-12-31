"""The simple measure: how many extra visits a way of choosing customers would bring.

Nobody can see the same customer both with and without the ad. But the ad was given out at random,
so inside any group of customers the visit rate with the ad minus the rate without it is a fair
estimate of what the ad added. See adjust.py for the stricter measure used for the main results.
"""

import numpy as np

PER = 1_000_000  # results are quoted for a list of one million customers


def positions(score: np.ndarray, seed: int = 3) -> np.ndarray:
    """Each customer's place in the queue, from 0 (first) to 1. Equal scores are put in random order,
    because the order of rows in the file must not decide who gets an ad."""
    tie = np.random.default_rng(seed).permutation(len(score))
    order = np.lexsort((tie, -score))
    place = np.empty(len(score), dtype=np.float64)
    place[order] = (np.arange(len(score)) + 0.5) / len(score)
    return place


class Cells:
    """Customers counted by which models picked them, group, and what they did.

    With only a few hundred counts, drawing the whole test set again takes one multinomial draw
    instead of millions of row draws, and every model is compared on the same redrawn customers.
    """

    def __init__(self, data, picks: list[np.ndarray]):
        self.models = len(picks)
        code = np.zeros(len(data), dtype=np.int64)
        for pick in picks:
            code = code * 2 + pick
        for flag in (data.treatment, data.visit, data.conversion, data.exposure):
            code = code * 2 + flag
        self.counts = np.bincount(code, minlength=2 ** (self.models + 4))
        self.kept = np.flatnonzero(self.counts)

    def _bit(self, place: int) -> np.ndarray:
        """True for the cells where the bit `place` steps from the right is set."""
        return (self.kept >> place) & 1 == 1

    def picked(self, model: int) -> np.ndarray:
        return self._bit(4 + self.models - 1 - model)

    def draws(self, times: int, seed: int = 5) -> np.ndarray:
        """First row: the real counts. Other rows: the test set drawn again."""
        real = self.counts[self.kept]
        again = np.random.default_rng(seed).multinomial(real.sum(), real / real.sum(), size=times)
        return np.vstack([real, again])

    def extra(self, counts: np.ndarray, model: int | None, outcome: str = "visit") -> np.ndarray:
        """Extra outcomes per million listed customers when the ad goes to this model's picks."""
        chosen = np.ones(len(self.kept), dtype=bool) if model is None else self.picked(model)
        on = self._bit(3)
        did = self._bit({"visit": 2, "conversion": 1, "exposure": 0}[outcome])

        def total(mask):
            return counts[:, mask].sum(axis=1)

        with np.errstate(invalid="ignore", divide="ignore"):
            rate_on = total(chosen & on & did) / total(chosen & on)
            rate_off = total(chosen & ~on & did) / total(chosen & ~on)
        return (rate_on - rate_off) * total(chosen) / counts.sum(axis=1) * PER


def interval(draws: np.ndarray) -> dict:
    low, high = np.percentile(draws[1:], [2.5, 97.5])
    return {"value": round(float(draws[0]), 1), "low": round(float(low), 1), "high": round(float(high), 1)}


def at_budget(data, places: dict, shares: dict | float, times: int = 1000) -> dict:
    """Extra visits for every model when each may pick its first `share` of customers."""
    names = list(places)
    if not isinstance(shares, dict):
        shares = dict.fromkeys(names, shares)
    cells = Cells(data, [places[name] < shares[name] for name in names])
    counts = cells.draws(times)
    everyone = cells.extra(counts, None)
    visits = {name: cells.extra(counts, i) for i, name in enumerate(names)}
    out = {}
    for i, name in enumerate(names):
        out[name] = {
            "share": round(float(shares[name]), 5),
            "visits": interval(visits[name]),
            "conversions": interval(cells.extra(counts, i, "conversion")),
            "over_random": interval(visits[name] - everyone * shares[name]),
        }
        if name != "likely" and "likely" in visits:
            out[name]["over_likely"] = interval(visits[name] - visits["likely"])
            with np.errstate(divide="ignore", invalid="ignore"):  # tiny made-up samples can hold zero visits
                out[name]["percent_over_likely"] = interval(100 * (visits[name] / visits["likely"] - 1))
    if len(set(shares.values())) == 1:
        out["random"] = {"share": out[names[0]]["share"], "visits": interval(everyone * shares[names[0]])}
    return out


def auc(truth: np.ndarray, score: np.ndarray) -> float:
    """Chance that a random 1 scores above a random 0, with ties counted as half."""
    _, where, sizes = np.unique(score, return_inverse=True, return_counts=True)
    middle = np.cumsum(sizes) - (sizes - 1) / 2
    ones = int(truth.sum())
    zeros = len(truth) - ones
    return float((middle[where][truth == 1].sum() - ones * (ones + 1) / 2) / (ones * zeros))
