"""The stricter measure: allows for uneven groups, and can hold the number of shown ads equal.

Two problems with simply subtracting visit rates showed up in the real data:

1. The group that could be shown ads was not quite like the group that could not. Each customer is
   therefore weighted by how likely someone with those features was to be in their group, and a
   model's guess of the visit rate fills in the rest. The result is right if either part is right.
2. Being put in the campaign is not the same as seeing an ad. Customers picked by one method may see
   far more ads than those picked by another, which would cost more. So methods are also compared
   after the same number of people have actually been reached.
"""

import numpy as np

PER = 1_000_000
PAIRS = [("corrected", "likely", "visits"), ("uplift_buyers", "likely_buyers", "purchases")]


def outcomes(t, y, on, off, chance) -> tuple[np.ndarray, np.ndarray]:
    """For each customer, an estimate of the outcome with the ad and without it."""
    return on + t * (y - on) / chance, off + (1 - t) * (y - off) / (1 - chance)


def interval(value: float, spread: float) -> dict:
    margin = 1.96 * spread
    return {"value": round(value, 1), "low": round(value - margin, 1), "high": round(value + margin, 1)}


def total(values: np.ndarray, times: float = PER) -> dict:
    """Average over the whole list, with a 95% range, per million listed customers."""
    return interval(float(values.mean()) * times, float(values.std()) / len(values) ** 0.5 * times)


def percent_more(a: np.ndarray, b: np.ndarray) -> dict:
    """How much larger a's total is than b's, in percent. Both come from the same customers."""
    ratio = float(a.mean() / b.mean())
    wobble = (a - ratio * b) / b.mean()
    return interval(100 * (ratio - 1), 100 * float(wobble.std()) / len(a) ** 0.5)


class Adjusted:
    def __init__(self, data, chance, visit_models, buy_models):
        t = data.treatment
        self.visit_on, self.visit_off = outcomes(t, data.visit, *visit_models, chance)
        buy_on, buy_off = outcomes(t, data.conversion, *buy_models, chance)
        self.effects = {"visits": self.visit_on - self.visit_off, "purchases": buy_on - buy_off}
        self.reached = t * data.exposure / chance  # people who saw the ad, if everyone were in the campaign

    def shares_for_reach(self, places: dict, part: float) -> dict:
        """How far down its queue each method goes before `part` of all reachable people are reached."""
        if part >= 1:
            return dict.fromkeys(places, 1.0)
        out = {}
        for name, place in places.items():
            order = np.argsort(place)
            used = np.cumsum(self.reached[order])
            out[name] = float(place[order[min(len(order) - 1, np.searchsorted(used, part * used[-1]) + 1)]])
        return out

    def compare(self, places: dict, shares: dict, base: str = "likely") -> dict:
        """Extra visits and purchases for each method, and each one's gain over `base`."""
        picks = {name: places[name] < shares[name] for name in places}
        gained = {n: {k: e * pick for k, e in self.effects.items()} for n, pick in picks.items()}
        out = {}
        for name in places:
            out[name] = {"share": round(shares[name], 5)}
            out[name] |= {kind: total(values) for kind, values in gained[name].items()}
            out[name]["reached"] = total(self.reached * picks[name])
            if name != base:
                for kind, values in gained[name].items():
                    other = gained[base][kind]
                    out[name][f"more_{kind}"] = total(values - other)
                    out[name][f"percent_more_{kind}"] = percent_more(values, other)
        return out

    def curves(self, places: dict) -> dict:
        """Every budget from 1% to 100%, counted in customers and in people reached."""
        out = {"customers": [], "reach": []}
        orders = {name: np.argsort(place) for name, place in places.items()}
        reach = {name: np.cumsum(self.reached[order]) for name, order in orders.items()}
        sums = {
            name: {kind: (np.cumsum(e[order]), np.cumsum(e[order] ** 2)) for kind, e in self.effects.items()}
            for name, order in orders.items()
        }
        n = len(self.reached)
        for percent in range(1, 101):
            for budget, rows in out.items():
                point, last = {"percent": percent}, {}
                for name in places:
                    if budget == "customers":
                        k = round(n * percent / 100)
                    else:
                        k = min(n, int(np.searchsorted(reach[name], percent / 100 * reach[name][-1])) + 1)
                    last[name] = places[name][orders[name][k - 1]]
                    point[name] = {
                        "share": round(k / n, 5),
                        "reached": round(float(reach[name][k - 1]) / n * PER),
                    }
                    for kind, (first, second) in sums[name].items():
                        mean = float(first[k - 1]) / n
                        spread = (float(second[k - 1]) / n - mean**2) ** 0.5 / n**0.5
                        point[name][kind] = interval(mean * PER, spread * PER)
                for name, base, kind in PAIRS:
                    if name in places and base in places:
                        gap = self.effects[kind] * (
                            (places[name] <= last[name]) * 1.0 - (places[base] <= last[base])
                        )
                        point[f"{name}_over_{base}"] = total(gap)
                rows.append(point)
        return out

    def groups(self, place: np.ndarray, count: int = 10) -> list[dict]:
        """Visit rates in percent with and without the ad, from the front of the queue to the back."""
        number = np.minimum((place * count).astype(int), count - 1)
        out = []
        for i in range(count):
            here = number == i
            on, off = self.visit_on[here], self.visit_off[here]
            lift, margin = (on - off).mean(), 1.96 * (on - off).std() / here.sum() ** 0.5
            row = {"with_ad": on.mean(), "without_ad": off.mean(), "lift": lift}
            row |= {"low": lift - margin, "high": lift + margin}
            out.append({key: round(100 * float(value), 3) for key, value in row.items()})
        return out


def largest_gap(data, chance=None) -> float:
    """The biggest difference between the two groups' average features, in standard deviations."""
    x, on = data.x.astype(np.float64), data.treatment == 1
    weight = np.ones(len(x)) if chance is None else np.where(on, 1 / chance, 1 / (1 - chance))
    a = np.average(x[on], axis=0, weights=weight[on])
    b = np.average(x[~on], axis=0, weights=weight[~on])
    return round(float((np.abs(a - b) / x.std(0)).max()), 4)
