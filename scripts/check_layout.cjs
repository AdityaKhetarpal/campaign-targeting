// Fails if any part of the page is off screen or scrolls sideways, at phone to desktop widths.
const { chromium } = require("playwright");
const path = require("path");
const sizes = [[320, 640], [360, 740], [390, 844], [430, 932], [600, 960], [768, 1024], [800, 1000], [801, 1000], [844, 390], [1024, 768], [1440, 900]];
const wide = () => {
  const w = document.documentElement.clientWidth, bad = [];
  if (document.documentElement.scrollWidth > w) bad.push("page scrolls sideways");
  for (const e of document.querySelectorAll("body *")) {
    if (!e.getClientRects().length || e.closest(".skip, thead, .switch input")) continue;
    const r = e.getBoundingClientRect();
    if (r.right > w + 1 || r.left < -1) bad.push(`${e.tagName} "${e.textContent.trim().slice(0, 30)}" is off screen`);
  }
  return [...new Set(bad)];
};
(async () => {
  const browser = await chromium.launch(process.env.CI ? { channel: "chrome" } : {});
  const problems = [];
  await Promise.all(sizes.map(async ([width, height]) => {
    const page = await browser.newPage({ viewport: { width, height } });
    page.on("pageerror", (e) => problems.push(`${width}: ${e.message}`));
    await page.goto("file://" + path.join(__dirname, "..", "web", "index.html"));
    await page.click("summary");
    for (const goal of ["visits", "purchases"]) for (const budget of ["1", "10", "60", "100"]) {
      await page.click(`.switch label:has(input[value=${goal}])`);
      await page.fill("#budget", budget);
      (await page.evaluate(wide)).forEach((b) => problems.push(`${width} ${goal} ${budget}: ${b}`));
    }
    if (process.env.SHOTS) {
      await page.click(".switch label");
      await page.fill("#budget", "10");
      await page.screenshot({ path: `${process.env.SHOTS}/${width}.png`, fullPage: true });
    }
  }));
  await browser.close();
  problems.forEach((p) => console.error(p));
  console.log(`${sizes.length} screen sizes checked, ${problems.length} problems`);
  process.exitCode = problems.length ? 1 : 0;
})();
