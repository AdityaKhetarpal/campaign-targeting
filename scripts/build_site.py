"""Build web/index.html and the README table from results/results.json. Never edit web/index.html by hand."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/AdityaKhetarpal/campaign-targeting"
RESULT = json.loads((ROOT / "results/results.json").read_text())
CURVE = RESULT["curves"]["reach"]
ROWS = [1, 5, 10, 20, 30, 50, 70, 100]
NEW, OLD = "corrected", "likely"


def indian(value: float) -> str:
    """12345678 as 1,23,45,678."""
    digits = str(abs(round(value)))
    head, tail = digits[:-3], digits[-3:]
    head = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head)
    return ("−" if round(value) < 0 else "") + (f"{head},{tail}" if head else tail)


def span(block: dict) -> str:
    return f"{indian(block['low'])} to {indian(block['high'])}"


def thousand(value: float) -> str:
    return indian(round(value, -3))


def table() -> str:
    def cell(label: str, block: dict, kind: str) -> str:
        return f'<td data-is="{label}">{indian(block[kind]["value"])}<small>{span(block[kind])}</small></td>'

    rows = "".join(
        f'<tr><th scope="row">{indian(p[NEW]["reached"])} <small>people reached</small></th>'
        + cell("Visits, changed first", p[NEW], "visits")
        + cell("Visits, likely first", p[OLD], "visits")
        + cell("Purchases, changed first", p["uplift_buyers"], "purchases")
        + cell("Purchases, likely first", p["likely_buyers"], "purchases")
        + "</tr>"
        for p in (CURVE[n - 1] for n in ROWS)
    )
    return (
        '<table class="stack"><caption>Extra visits and purchases for every 10 lakh customers, with 95% ranges</caption>'
        '<thead><tr><th scope="col">Budget</th><th scope="col">Visits, changed first</th><th scope="col">Visits, likely first</th>'
        '<th scope="col">Purchases, changed first</th><th scope="col">Purchases, likely first</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )


def tenths() -> str:
    groups = RESULT["groups"][NEW]
    most = max(g["lift"] for g in groups)
    names = {0: "Most changed", 9: "Least changed"}
    rows = "".join(
        f'<tr><th scope="row">{names.get(i, f"Group {i + 1}")}</th><td>{g["without_ad"]:.1f}%</td>'
        f'<td>{g["with_ad"]:.1f}%</td><td><span class="cell">'
        f'<i style="width:{max(0, 62 * g["lift"] / most):.1f}%"></i>{g["lift"]:.2f}</span></td></tr>'
        for i, g in enumerate(groups)
    )
    return (
        '<table class="tenths"><thead><tr><th scope="col">Group</th><th scope="col">Visit without the ad</th>'
        '<th scope="col">Visit with the ad</th><th scope="col" style="text-align:left">Added by the ad (points)</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )


def chart_data() -> str:
    def three(block: dict) -> list:
        return [block["value"], block["low"], block["high"]]

    points = []
    for p in CURVE:
        point = {"percent": p["percent"], "reached": p[NEW]["reached"]}
        for name in (OLD, NEW, "likely_buyers", "uplift_buyers"):
            point[name] = {kind: three(p[name][kind]) for kind in ("visits", "purchases")}
        for name in ("corrected_over_likely", "uplift_buyers_over_likely_buyers"):
            point[name] = three(p[name])
        points.append(point)
    return json.dumps(points, separators=(",", ":"))


def facts() -> dict:
    """Numbers used in sentences. The checks stop the build if the results no longer support the words."""
    small = RESULT["reach"]["10%"][NEW]
    gaps = [p["corrected_over_likely"] for p in CURVE]
    clear = next(i for i, g in enumerate(gaps) if g["low"] <= 0)  # budgets 1..clear are clear wins
    behind = next(i for i, g in enumerate(gaps) if g["high"] < 0) + 1
    buys = [p["uplift_buyers_over_likely_buyers"] for p in CURVE]
    last = RESULT["groups"][NEW][9]
    assert small["more_visits"]["low"] > 0 and clear >= 10
    assert not any(g["low"] > 0 for g in gaps[clear:]) and behind > clear
    assert not any(b["low"] > 0 for b in buys[:99])
    assert last["low"] < 0 < last["high"]
    whole = CURVE[99][OLD]["visits"]["value"]
    data = RESULT["data"]
    simple = 10 * RESULT["simple"]["10%"]["random"]["visits"]["value"]  # the whole test list, by subtraction
    picks = RESULT["customers"]["10%"]
    buy = RESULT["reach"]["10%"][NEW]["percent_more_purchases"]
    assert buy["high"] < 0
    return {
        "MILLIONS": f"{data['rows'] / 1e6:.0f}",
        "ROWS": indian(data["rows"]),
        "TEST": f"{data['parts']['test'] / 1e6:.1f}",
        "FULL": indian(CURVE[99][OLD]["reached"]),
        "SMALL": indian(CURVE[9][NEW]["reached"]),
        "PCT10": f"{small['percent_more_visits']['value']:.0f}",
        "CLEAR": thousand(CURVE[clear - 1][NEW]["reached"]),
        "BEHIND": thousand(CURVE[behind - 1][NEW]["reached"]),
        # The dataset page gives an average purchase rate of 0.292%.
        "BUYRATE": "0.3",
        "ANYWAY": f"{last['without_ad']:.0f}",
        "MOREADS": f"{100 * (picks[NEW]['reached']['value'] / picks[OLD]['reached']['value'] - 1):.0f}",
        "OVERSTATED": f"{100 * (simple / whole - 1):.0f}",
        "FEWERBUYS": f"{-buy['value']:.0f}",
    }


def readme_table() -> str:
    out = [
        "| People reached | Extra visits, new model | Extra visits, likely visitors | Difference (95% range) |",
        "|---:|---:|---:|---:|",
    ]
    for part, block in RESULT["reach"].items():
        new, old = block[NEW], block[OLD]
        gap, pc = new["more_visits"], new["percent_more_visits"]
        out.append(
            f"| {indian(CURVE[int(part[:-1]) - 1][NEW]['reached'])} | {indian(new['visits']['value'])} | {indian(old['visits']['value'])} "
            f"| **{pc['value']:+.0f}%**, {indian(gap['value'])} ({span(gap)}) |"
        )
    out += [
        "",
        "| People reached | Extra purchases, new model trained on purchases | Extra purchases, likely buyers | Difference (95% range) |",
        "|---:|---:|---:|---:|",
    ]
    for part, block in RESULT["buyers"].items():
        new, old = block["uplift_buyers"], block["likely_buyers"]
        gap, pc = new["more_purchases"], new["percent_more_purchases"]
        out.append(
            f"| {indian(CURVE[int(part[:-1]) - 1][NEW]['reached'])} | {indian(new['purchases']['value'])} | {indian(old['purchases']['value'])} "
            f"| **{pc['value']:+.0f}%**, {indian(gap['value'])} ({span(gap)}) |"
        )
    return "\n".join(out)


def build() -> str:
    logo = (ROOT / "web/favicon.svg").read_text().strip()
    logo = logo.replace("<svg ", '<svg width="28" height="28" aria-hidden="true" ', 1)
    values = facts() | {
        "LOGO": logo,
        "TABLE": table(),
        "TENTHS": tenths(),
        "DATA": chart_data(),
        "REPO": REPO,
    }
    page = (ROOT / "site/template.html").read_text()
    for name in ("style.css", "app.js"):
        page = page.replace(f"[[{name}]]", (ROOT / "site" / name).read_text())
    for key, value in values.items():
        page = page.replace(f"[[{key}]]", value)
    left = re.findall(r"\[\[[A-Z0-9]+\]\]", page)
    if left:
        raise SystemExit(f"Unfilled: {left}")
    return page


if __name__ == "__main__":
    readme = ROOT / "README.md"
    text = re.sub(
        r"(<!-- results -->\n).*?(<!-- /results -->)",
        lambda m: m[1] + readme_table() + "\n" + m[2],
        readme.read_text(),
        flags=re.S,
    )
    readme.write_text(text)
    out = ROOT / "web/index.html"
    out.write_text(build())
    print(f"web/index.html, {out.stat().st_size / 1024:.0f} KB", facts())
