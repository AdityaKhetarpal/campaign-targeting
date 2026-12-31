const $ = (id) => document.getElementById(id);
const whole = (n) => Math.round(n).toLocaleString("en-IN");
const COLOR = { uplift: "#4b3cc4", likely: "#c26a00", other: "#8d89a3" };
const VIEW = {
  visits: {
    rows: [["other", "At random", "random"], ["likely", "Likely visitors first", "likely"], ["uplift", "People the ad changes first", "corrected"]],
    pair: ["corrected_over_likely", "likely"], thing: "visits", rival: "picking likely visitors",
  },
  purchases: {
    rows: [["other", "At random", "random"], ["likely", "Likely buyers first", "likely_buyers"], ["uplift", "People the ad turns into buyers first", "uplift_buyers"]],
    pair: ["uplift_buyers_over_likely_buyers", "likely_buyers"], thing: "purchases", rival: "picking likely buyers",
  },
};
// At random, the first 10% of the reach brings 10% of all the extra visits.
const value = (point, key, kind) => key === "random" ? (DATA[99].likely[kind][0] * point.percent) / 100 : point[key][kind][0];

function draw() {
  const kind = document.querySelector("input[name=goal]:checked").value, view = VIEW[kind];
  const point = DATA[$("budget").value - 1];
  $("reach").textContent = whole(point.reached);
  $("budget").setAttribute("aria-valuetext", whole(point.reached) + " people reached");
  const top = Math.max(...view.rows.map((r) => value(point, r[2], kind)), 1);
  view.rows.forEach(([color, name, key], i) => {
    const row = $("rows").children[i], v = value(point, key, kind);
    row.children[0].textContent = name;
    const [bar, num] = row.children[1].children;
    bar.className = "bar " + color;
    bar.style.width = `calc((100% - 76px) * ${Math.max(0, v) / top})`;
    num.textContent = whole(v);
  });
  const [gap, low, high] = point[view.pair[0]], base = point[view.pair[1]][kind][0];
  const clear = low > 0 || high < 0, share = Math.round((100 * Math.abs(gap)) / base);
  $("say").textContent = !clear
    ? `At this budget there is no clear winner between the two models.`
    : gap > 0 ? `Asking who the ad changes brings ${whole(gap)} more extra ${view.thing} than ${view.rival}${share <= 300 ? `, or ${share}% more` : ""}.`
      : `Asking who the ad changes brings ${whole(-gap)} fewer extra ${view.thing} than ${view.rival}, or ${share}% fewer.`;
  $("range").textContent = `Difference: ${whole(gap)}. With 95% confidence it lies between ${whole(low)} and ${whole(high)}.`;
}
document.querySelectorAll("#budget, input[name=goal]").forEach((e) => e.addEventListener("input", draw));
draw();

// Line charts with a crosshair. Every value is also in the table below them.
const NS = "http://www.w3.org/2000/svg";
const add = (parent, tag, attrs, text) => {
  const e = parent.appendChild(document.createElementNS(NS, tag));
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
};
function chart(box) {
  const kind = box.dataset.kind, view = VIEW[kind], step = kind === "visits" ? 2000 : 250;
  const W = Math.max(280, box.clientWidth), H = 290, L = 46, R = 8, T = 10, B = 44;
  const most = Math.max(...DATA.map((p) => Math.max(...view.rows.slice(1).map((r) => p[r[2]][kind][0]))));
  const max = Math.ceil(most / step) * step;
  const x = (pc) => L + ((W - L - R) * pc) / 100, y = (v) => H - B - ((H - T - B) * v) / max;
  box.replaceChildren();
  const svg = add(box, "svg", { viewBox: `0 0 ${W} ${H}`, tabindex: 0, role: "img", "aria-label": box.dataset.label + " Use the left and right arrow keys to read values." });
  for (let v = 0; v <= max; v += step) {
    add(svg, "line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) });
    add(svg, "text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, whole(v));
  }
  const full = DATA[99].reached;
  for (const n of W < 420 ? [0, 10000, 20000, 30000] : [0, 5000, 10000, 15000, 20000, 25000, 30000, 35000])
    add(svg, "text", { x: x((100 * n) / full), y: H - B + 20, "text-anchor": "middle" }, whole(n));
  add(svg, "text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, "People reached by the ad");
  for (const [color, , key] of view.rows) {
    const points = [[0, 0], ...DATA.map((p) => [p.percent, value(p, key, kind)])];
    add(svg, "polyline", { points: points.map(([a, b]) => `${x(a).toFixed(1)},${y(b).toFixed(1)}`).join(" "), fill: "none", stroke: COLOR[color], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
  }
  const cross = add(svg, "line", { class: "cross", y1: T, y2: H - B, visibility: "hidden" });
  const dots = view.rows.map(([color]) => add(svg, "circle", { r: 5, fill: COLOR[color], stroke: "#fff", "stroke-width": 2, visibility: "hidden" }));
  const tip = box.appendChild(Object.assign(document.createElement("div"), { className: "tip", hidden: true }));
  let at = 10;
  const show = (pc) => {
    at = Math.min(100, Math.max(1, Math.round(pc)));
    const p = DATA[at - 1];
    cross.setAttribute("x1", x(at)); cross.setAttribute("x2", x(at)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(Object.assign(document.createElement("span"), { textContent: whole(p.reached) + " reached" }));
    view.rows.forEach(([color, name, key], i) => {
      const v = value(p, key, kind);
      dots[i].setAttribute("cx", x(at)); dots[i].setAttribute("cy", y(v)); dots[i].setAttribute("visibility", "visible");
    });
    [...view.rows].reverse().forEach(([color, name, key]) => {
      const line = tip.appendChild(document.createElement("div")), i = line.appendChild(document.createElement("i"));
      i.style.background = COLOR[color];
      line.append(Object.assign(document.createElement("b"), { textContent: whole(value(p, key, kind)) }), " ",
        Object.assign(document.createElement("span"), { textContent: { other: "random", likely: "likely", uplift: "changed" }[color] }));
    });
    tip.hidden = false;
    const left = x(at) + 14;
    tip.style.left = Math.max(0, left + 176 > W ? x(at) - 190 : left) + "px";
    tip.style.top = (at < 50 ? T : H - B - 104) + "px";
  };
  const hide = () => { tip.hidden = true; [cross, ...dots].forEach((e) => e.setAttribute("visibility", "hidden")); };
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    show((100 * (((e.clientX - box.left) * W) / box.width - L)) / (W - L - R));
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => svg.matches(":focus-visible") && show(at));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (e) => {
    const move = { ArrowLeft: -1, ArrowRight: 1, Home: -100, End: 100 }[e.key];
    if (move) { e.preventDefault(); show(at + move); }
  });
}
const boxes = [...document.querySelectorAll(".chart")];
const all = () => boxes.forEach(chart);
all();
let width = innerWidth;
addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; all(); } });
