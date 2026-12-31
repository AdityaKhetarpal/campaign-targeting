"""Command line: `targeting run` for the real data, `targeting synth` for made-up data."""

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import evaluate as ev
from .adjust import Adjusted, largest_gap
from .data import download, fingerprint, read, split
from .models import LABELS, UPLIFT, Scorer
from .synth import customers, write

BUDGETS = [0.1, 0.2, 0.3]  # decided before the test part was opened


def choose(data, places: dict) -> tuple[str, dict]:
    """The uplift model with the most extra visits, averaged over the three budgets."""
    results = [ev.at_budget(data, places, share, times=1) for share in BUDGETS]
    averages = {
        name: round(float(np.mean([r[name]["visits"]["value"] for r in results])), 1) for name in places
    }
    return max(UPLIFT, key=averages.get), averages


def run(path: Path, out: Path) -> dict:
    start = time.time()

    def say(text):
        print(f"[{time.time() - start:6.0f}s] {text}", flush=True)

    say(f"reading {path}")
    data = read(path)
    parts = split(data)
    summary = {
        "rows": len(data),
        "treated_share": round(float(data.treatment.mean()), 4),
        "visit_rate_with_ad": round(100 * float(data.visit[data.treatment == 1].mean()), 3),
        "visit_rate_without_ad": round(100 * float(data.visit[data.treatment == 0].mean()), 3),
        "saw_ad_share": round(100 * float(data.exposure[data.treatment == 1].mean()), 3),
        "distinct_customers": int(len(np.unique(fingerprint(data.x)))),
        "parts": {name: int(len(rows)) for name, rows in parts.items()},
    }
    say(f"training on {summary['parts']['train']:,} customers")
    scorer = Scorer().fit(data.take(parts["train"]), say)

    say("choosing the uplift model")
    held = data.take(parts["choose"])
    winner, averages = choose(held, {n: ev.positions(s) for n, s in scorer.scores(held.x).items()})
    del held

    say(f"chose {winner}; scoring the test part once")
    test = data.take(parts["test"])
    del data
    places = {n: ev.positions(s) for n, s in scorer.scores(test.x).items()}
    chance = scorer.chance_of_ad(test.x)
    strict = Adjusted(test, chance, scorer.visit_rates(test.x), scorer.purchase_rates(test.x))
    pair = {name: places[name] for name in dict.fromkeys(("likely", winner, "corrected"))}
    buyers = {n: ev.positions(s) for n, s in scorer.buyer_scores(test.x).items()}
    say("measuring")
    result = {
        "measured_on": date.today().isoformat(),
        "machine_cpus": os.cpu_count(),
        "data": summary,
        "labels": LABELS,
        "winner": winner,
        "choose_average": averages,
        "balance": {
            "auc": round(ev.auc(test.treatment, chance), 4),
            "gap_before": largest_gap(test),
            "gap_after": largest_gap(test, chance),
        },
        "simple": {f"{s:.0%}": ev.at_budget(test, places, s, times=2000) for s in BUDGETS},
        "customers": {f"{s:.0%}": strict.compare(places, dict.fromkeys(places, s)) for s in BUDGETS},
        "reach": {f"{s:.0%}": strict.compare(places, strict.shares_for_reach(places, s)) for s in BUDGETS},
        "groups": {name: strict.groups(place) for name, place in pair.items()},
        "buyers": {
            f"{s:.0%}": strict.compare(buyers, strict.shares_for_reach(buyers, s), base="likely_buyers")
            for s in BUDGETS
        },
        "curves": strict.curves(pair | buyers),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    say(f"wrote {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="targeting", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    real = commands.add_parser("run", help="train, choose and measure")
    real.add_argument("--data", type=Path, help="CSV file; downloaded to data/ when left out")
    real.add_argument("--out", type=Path, default=Path("results/results.json"))
    fake = commands.add_parser("synth", help="write made-up customers to a CSV file")
    fake.add_argument("path", type=Path)
    fake.add_argument("--rows", type=int, default=200_000)
    args = parser.parse_args()
    if args.command == "synth":
        write(customers(args.rows)[0], args.path)
    else:
        run(args.data or download(Path("data")), args.out)


if __name__ == "__main__":
    main()
