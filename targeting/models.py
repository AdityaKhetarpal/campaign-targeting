"""Four ways to score customers, plus the checks they need.

Each score answers "who should get the ad first?". They differ in the question behind it:

likely       Who is most likely to visit?                     (the usual way, blind to the ad's effect)
one_model    One model that is told whether the ad was on.    Score: ad on minus ad off.
two_models   One model for each group.                        Score: difference of the two.
corrected    Two models, then a third trained on their        (a "doubly robust" learner)
             corrected errors to predict the difference itself.

Two more look at purchases instead of visits. They were added after the first results showed that
extra visits and extra purchases come from different people, and they were tested once, as they are:

likely_buyers   Who is most likely to buy?
uplift_buyers   The corrected method, trained on purchases.
"""

import lightgbm as lgb
import numpy as np

from .data import Data

LABELS = {
    "likely": "Likely visitors",
    "one_model": "Uplift, one model",
    "two_models": "Uplift, two models",
    "corrected": "Uplift, corrected",
    "likely_buyers": "Likely buyers",
    "uplift_buyers": "Uplift for purchases",
}
UPLIFT = ["one_model", "two_models", "corrected"]
BASE = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 1000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 7,
    "verbosity": -1,
    "deterministic": True,
    "force_row_wise": True,
}


def fit(x, y, objective: str, **changes) -> lgb.Booster:
    """Train on nine tenths and stop when the last tenth no longer improves."""
    held = np.random.default_rng(7).random(len(y)) < 0.1
    params = BASE | {"objective": objective} | changes
    train = lgb.Dataset(x[~held], y[~held], params=params, free_raw_data=True)
    check = lgb.Dataset(x[held], y[held], reference=train)
    return lgb.train(
        params, train, 600, valid_sets=[check], callbacks=[lgb.early_stopping(30, verbose=False)]
    )


def with_flag(x: np.ndarray, flag) -> np.ndarray:
    return np.column_stack([x, np.broadcast_to(np.asarray(flag, dtype=np.float32), len(x))])


class Scorer:
    """Trains every model on one part of the data, then scores any other part."""

    def fit(self, data: Data, say=print) -> "Scorer":
        x, t, y = data.x, data.treatment, data.visit
        on, off = t == 1, t == 0
        self.share_treated = float(t.mean())
        say("likely visitors")
        self.likely = fit(x, y, "binary")
        say("one model")
        self.one = fit(with_flag(x, t), y, "binary")
        say("two models")
        self.ad_on = fit(x[on], y[on], "binary")
        self.ad_off = fit(x[off], y[off], "binary")
        say("corrected model")
        self.corrected = fit(x, self._targets(x, t, y), "regression", min_data_in_leaf=5000)
        say("likely buyers and uplift for purchases")
        bought = data.conversion
        self.buyers = fit(x, bought, "binary")
        self.buyers_corrected = fit(x, self._targets(x, t, bought), "regression", min_data_in_leaf=5000)
        say("purchases, used only to measure")
        self.buy_on = fit(x[on], data.conversion[on], "binary")
        self.buy_off = fit(x[off], data.conversion[off], "binary")
        say("who was given the ad")
        self.assigned = fit(x, t, "binary", min_data_in_leaf=5000)
        return self

    def _targets(self, x, t, y) -> np.ndarray:
        """A noisy but unbiased guess of the ad's effect on each customer.

        The two helper models never see the rows they are asked about, so they cannot repeat what
        they memorised.
        """
        half = np.random.default_rng(11).random(len(y)) < 0.5
        out = np.empty(len(y), dtype=np.float32)
        for learn, apply in ((half, ~half), (~half, half)):
            on = fit(x[learn & (t == 1)], y[learn & (t == 1)], "binary").predict(x[apply])
            off = fit(x[learn & (t == 0)], y[learn & (t == 0)], "binary").predict(x[apply])
            out[apply] = effect_scores(t[apply], y[apply], on, off, self.share_treated)
        return out

    def scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "likely": self.likely.predict(x),
            "one_model": self.one.predict(with_flag(x, 1)) - self.one.predict(with_flag(x, 0)),
            "two_models": self.ad_on.predict(x) - self.ad_off.predict(x),
            "corrected": self.corrected.predict(x),
        }

    def buyer_scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "likely_buyers": self.buyers.predict(x),
            "uplift_buyers": self.buyers_corrected.predict(x),
        }

    def chance_of_ad(self, x: np.ndarray) -> np.ndarray:
        """How likely a customer with these features was to be in the group that could see ads."""
        return np.clip(self.assigned.predict(x), 0.5, 0.98)

    def visit_rates(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.ad_on.predict(x), self.ad_off.predict(x)

    def purchase_rates(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.buy_on.predict(x), self.buy_off.predict(x)


def effect_scores(t, y, on, off, chance) -> np.ndarray:
    """The two models' difference, corrected by how wrong each model was on the real outcome."""
    return on - off + t * (y - on) / chance - (1 - t) * (y - off) / (1 - chance)
