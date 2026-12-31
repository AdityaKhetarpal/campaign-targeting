# Campaign Targeting

**A model that finds customers who visit because of an ad, not those who would have come anyway. Tested on 14 million real customers.**

**Live site:** https://campaign-targeting-ak.vercel.app

[![CI](https://github.com/AdityaKhetarpal/campaign-targeting/actions/workflows/ci.yml/badge.svg)](https://github.com/AdityaKhetarpal/campaign-targeting/actions/workflows/ci.yml)

## Results

Extra visits and purchases for every 10,00,000 (one million) listed customers, when both ways of choosing reach the
**same number of people**. "Extra" means it would not have happened without the ad.

<!-- results -->
| People reached | Extra visits, new model | Extra visits, likely visitors | Difference (95% range) |
|---:|---:|---:|---:|
| 3,536 | 1,253 | 841 | **+49%**, 411 (244 to 578) |
| 7,072 | 2,313 | 2,066 | **+12%**, 247 (20 to 475) |
| 10,608 | 3,246 | 3,197 | **+2%**, 50 (−216 to 315) |

| People reached | Extra purchases, new model trained on purchases | Extra purchases, likely buyers | Difference (95% range) |
|---:|---:|---:|---:|
| 3,536 | 406 | 437 | **-7%**, −31 (−78 to 16) |
| 7,072 | 604 | 645 | **-6%**, −40 (−80 to −1) |
| 10,608 | 693 | 730 | **-5%**, −37 (−70 to −4) |
<!-- /results -->

Measured on 4.2 million customers no model had seen. The live site has every budget from 1% to 100%.

## What I learned

- **It works for visits when the budget is small.** With a large budget the two ways of choosing are close, and picking
  likely visitors ends up slightly ahead.
- **It did not work for purchases.** A plain model of who is likely to buy did as well or better at every budget. Very
  few customers buy, so there is little to learn an ad's effect from.
- **Extra visits and extra purchases come from different people.** The model trained on visits brought far fewer extra
  purchases. Choosing what to train on mattered more than choosing the model.
- **"Same budget" is easy to get wrong.** With lists of equal size, the new model's picks also saw more ads. Comparing at
  the same number of people reached removes that advantage.
- **The two groups were not perfectly alike.** A model could tell them apart slightly better than chance, and simple
  subtraction overstated the campaign's effect. The main results allow for this.

## How it works

| Part | What it does |
|---|---|
| [`targeting/data.py`](targeting/data.py) | Downloads the data and splits it 50/20/30. Customers with identical details always land in the same part |
| [`targeting/models.py`](targeting/models.py) | Trains the usual model and three uplift models (S-learner, T-learner and doubly robust) with LightGBM |
| [`targeting/evaluate.py`](targeting/evaluate.py) | The simple measure: visit rate with the ad minus the rate without it, with bootstrap ranges |
| [`targeting/adjust.py`](targeting/adjust.py) | The strict measure: doubly robust estimates that allow for uneven groups, at the same number of people reached |

**Order of events.** The uplift model was chosen on the 20% part using the simple measure. The 30% part was then used for
the results. After seeing the first results I made two changes, and both are kept in the open: the strict measure became
the main one, because the groups were uneven, and two models trained on purchases were added. The choice of the uplift
model was not revisited. The simple measure is still in [`results/results.json`](results/results.json) under `simple`.

**The tests use made-up customers**, because only there is an ad's true effect known. They check that the models find the
right people, that the 95% ranges hold the truth about 95 times in 100, and that uneven groups fool the simple measure but
not the strict one.

## Run it yourself

You need Python 3.11 or newer and about 16 GB of memory. The run takes about 15 minutes on four processor cores.

```bash
pip install -e .
targeting run                       # downloads about 300 MB, trains, measures, writes results/results.json
python scripts/build_site.py        # rebuilds the website and the tables above
```

To try it offline in seconds with made-up customers:

```bash
targeting synth data/fake.csv
targeting run --data data/fake.csv --out /tmp/results.json
```

The published numbers come from the [Measure on the real data](.github/workflows/measure.yml) workflow.

## Limits

- One company's ad data with its details hidden, so it can't say what kind of person an ad changes.
- Criteo removed customers unevenly to hide its real results. Compare the methods with each other, not with a real campaign.
- Past data only. Nothing here was tested in a live campaign.
- The ranges treat each model as fixed. Training again on other customers would add some more uncertainty.

## Data and licence

The [Criteo Uplift Prediction Dataset](https://huggingface.co/datasets/criteo/criteo-uplift) is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which allows non-commercial use only. This
repository holds summary numbers, not the data or the trained models. The MIT licence covers the code alone.

> Diemert, Betlei, Renaudin and Amini. *A Large Scale Benchmark for Uplift Modeling.* AdKDD and TargetAd Workshop, KDD, 2018.
