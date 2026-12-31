"""The method is tested on made-up customers, because only there is the ad's true effect known."""

import numpy as np
import pytest

from targeting import evaluate as ev
from targeting.cli import run
from targeting.data import Data, read, split
from targeting.models import Scorer, effect_scores
from targeting.synth import customers, write


@pytest.fixture(scope="module")
def scored():
    train, _ = customers(120_000, seed=1)
    test, effect = customers(200_000, seed=2)
    scorer = Scorer().fit(train, say=lambda _: None)
    return test, effect, scorer, {n: ev.positions(s) for n, s in scorer.scores(test.x).items()}


def test_uplift_models_beat_likely_visitors_when_the_two_differ(scored):
    test, effect, _, places = scored
    result = ev.at_budget(test, places, 0.15, times=200)
    for name in ("one_model", "two_models", "corrected"):
        true = effect[places[name] < 0.15].sum() / len(test) * ev.PER
        assert true > 3 * effect[places["likely"] < 0.15].sum() / len(test) * ev.PER
        assert result[name]["over_likely"]["low"] > 0


def test_measured_extra_visits_match_the_truth(scored):
    test, effect, scorer, places = scored
    result = ev.at_budget(test, places, 0.2, times=400)
    effects = scorer.second_opinion(test)
    for name, place in places.items():
        true = effect[place < 0.2].sum() / len(test) * ev.PER
        measured = result[name]["visits"]
        room = measured["high"] - measured["low"]  # twice the usual margin, so the test is not flaky
        assert abs(measured["value"] - true) < room
        assert abs(ev.second_opinion(place, effects, 0.2)["value"] - true) < room


def test_interval_covers_the_truth_about_95_times_in_100():
    hits = 0
    for seed in range(200):
        data, effect = customers(20_000, seed=100 + seed)
        place = ev.positions(data.x[:, 1])
        got = ev.at_budget(data, {"m": place}, 0.3, times=200)["m"]["visits"]
        hits += got["low"] <= effect[place < 0.3].mean() * 0.3 * ev.PER <= got["high"]
    assert 180 <= hits <= 199


def test_full_budget_is_the_same_for_every_model(scored):
    test, _, _, places = scored
    result = ev.at_budget(test, places, 1.0, times=5)
    assert len({r["visits"]["value"] for r in result.values()}) == 1


def test_cells_agree_with_counting_rows_directly(scored):
    test, _, _, places = scored
    picked = places["likely"] < 0.1
    on, off = picked & (test.treatment == 1), picked & (test.treatment == 0)
    direct = (test.visit[on].mean() - test.visit[off].mean()) * picked.mean() * ev.PER
    assert ev.at_budget(test, places, 0.1, times=2)["likely"]["visits"]["value"] == pytest.approx(
        direct, abs=0.1
    )


def test_same_ads_budget_uses_the_same_number_of_shown_ads(scored):
    test, _, _, places = scored
    shown = (test.treatment == 1) & (test.exposure == 1)
    for name, share in ev.shares_for_ads(test, places, 0.3).items():
        assert (places[name][shown] < share).mean() == pytest.approx(0.3, abs=0.001)


def test_equal_scores_are_not_ordered_by_file_position():
    place = ev.positions(np.zeros(10_000))
    assert abs(np.corrcoef(place, np.arange(10_000))[0, 1]) < 0.05


def test_identical_customers_stay_in_one_part():
    data, _ = customers(5_000)
    twice = Data(
        np.vstack([data.x, data.x]),
        *(np.tile(getattr(data, n), 2) for n in ("treatment", "conversion", "visit", "exposure")),
    )
    parts = split(twice)
    assert sum(len(rows) for rows in parts.values()) == len(twice)
    for rows in parts.values():
        assert set(rows % 5_000) == {r for r in rows if r < 5_000}
    assert len(parts["train"]) / len(twice) == pytest.approx(0.5, abs=0.03)


def test_random_groups_look_random_and_uneven_groups_do_not(scored):
    test, _, scorer, _ = scored
    assert ev.balance(test, scorer.assigned.predict(test.x))["auc"] == pytest.approx(0.5, abs=0.01)
    assert ev.auc(np.array([0, 0, 1, 1]), np.array([1.0, 2.0, 2.0, 3.0])) == 0.875


def test_effect_scores_average_to_the_true_effect_even_with_useless_models():
    data, effect = customers(400_000, seed=9)
    scores = effect_scores(data.treatment, data.visit, 0.0, 0.0, 0.85)
    assert scores.mean() == pytest.approx(effect.mean(), abs=0.004)


def test_whole_run_and_bad_files(tmp_path):
    data, _ = customers(40_000)
    write(data, tmp_path / "fake.csv")
    result = run(tmp_path / "fake.csv", tmp_path / "out.json")
    assert len(result["curve"]) == 100 and result["data"]["rows"] == 40_000
    (tmp_path / "bad.csv").write_text("f0,visit\n1,1\n")
    with pytest.raises(SystemExit, match="no column named"):
        read(tmp_path / "bad.csv")
