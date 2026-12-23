import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "msedge" });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1100 },
  });
  page.setDefaultTimeout(35000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const base = "http://127.0.0.1:8000";
  const get = async (path) =>
    (await page.request.get(base + "/api/" + path)).json();
  const explain = async (values) =>
    (
      await page.request.post(base + "/api/explain", { data: { values } })
    ).json();
  const original = (await get("dataset/examples"))[0].values;
  const a = await explain(original);
  const changed = [...original];
  changed[0] = 23.451234;
  const b = await explain(changed);
  const ready = () => page.locator(".effects").waitFor();
  const input = page.locator("#radius_mean");
  const click = (name) =>
    page.getByRole("button", { name, exact: true }).click();
  const check = async () =>
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
    );
  await page.goto(base + "/#/what-if");
  await ready();
  assert.equal(Number(await input.inputValue()), original[0]);
  await input.fill("0.05");
  await page.getByText(/Enter radius_mean between/).waitFor();
  assert.equal(await page.locator(".effects").count(), 0);
  await input.fill(String(changed[0]));
  await ready();
  await page.waitForTimeout(500);
  await page.screenshot({ path: "whatif-preview.jpg", fullPage: true });
  await check();
  const pct = (x) =>
    x > 0 && x < 0.00005
      ? "<0.01%"
      : x < 1 && x > 0.99995
        ? ">99.99%"
        : (x * 100).toFixed(2) + "%";
  assert.deepEqual(
    await page.locator(".probability-line b").allTextContents(),
    [a, b].map((r) => r.label + " · " + pct(r.probability)),
  );
  const fmt = (x) => String(+x.toPrecision(5));
  const signed = (x) => (x > 0 ? "+" : "") + fmt(x);
  const cells = await page
    .locator(".scenario-table>div")
    .evaluateAll((rows) =>
      rows.map((r) => [...r.children].slice(1).map((el) => el.textContent)),
    );
  assert.deepEqual(
    cells[1],
    [a, b].map((r) => String(r.group)),
  );
  assert.deepEqual(
    cells.at(-2),
    [a, b].map((r) => fmt(r.score)),
  );
  assert.deepEqual(
    cells.at(-1),
    [a, b].map((r) => (r.flag ? "Flagged" : "No")),
  );
  await click("Show all 30 features");
  for (const kind of ["shap", "lime", "attr"]) {
    await page.getByLabel("Explanation method").selectOption(kind);
    const entries = await page
      .locator(".effect-row[data-name]")
      .evaluateAll((rows) =>
        rows.map((row) => [
          row.dataset.name,
          ...Array.from(row.children)
            .slice(-3)
            .map((n) => n.textContent),
        ]),
      );
    assert.equal(entries.length, 30);
    for (const [name, ...values] of entries)
      assert.deepEqual(
        values,
        [a[kind][name], b[kind][name], b[kind][name] - a[kind][name]].map(
          signed,
        ),
      );
  }
  console.log("PASS model comparison and 90 paired XAI values");
  const select = page.locator(".editor select");
  await select.selectOption("24");
  await page.locator("#smoothness_worst").fill("0.16");
  await ready();
  assert.equal(await page.locator(".edit-row").count(), 2);
  assert.equal(
    await page.getByLabel("Explanation method").inputValue(),
    "attr",
  );
  assert.equal(await page.locator(".effect-row[data-name]").count(), 30);
  await click("Restore radius_mean");
  await ready();
  assert.equal(await page.locator(".edit-row").count(), 1);
  await click("Reset");
  await ready();
  assert.deepEqual(
    await page.locator(".probability-line b").allTextContents(),
    [a, a].map((r) => r.label + " · " + pct(r.probability)),
  );
  await page.locator(".source select").selectOption("1");
  await ready();
  assert.notEqual(Number(await input.inputValue()), original[0]);
  await page
    .locator(".source select")
    .selectOption({ label: "Held-out WDBC \u00b7 84667401" });
  await ready();
  await select.selectOption("1");
  await page.getByRole("slider").press("ArrowRight");
  await ready();
  assert.equal(await page.locator(".edit-row").count(), 1);
  await page.locator("#texture_mean").fill("30");
  await ready();
  assert.deepEqual(
    await page.locator(".probability-line b").allTextContents(),
    ["Malignant \u00b7 56.38%", "Malignant \u00b7 99.33%"],
  );
  console.log("PASS texture example, slider and explanation selection");
  for (const width of [1100, 900, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await check();
  }
  await page.goto(base + "/#/analysis");
  await click("Load Real Dataset Example");
  await page.getByText(/865137/).waitFor();
  await input.fill("14.123456");
  await click("Continue");
  await click("Continue");
  await click("Run All Models");
  await page.getByRole("link", { name: "What-if analysis" }).click();
  await ready();
  assert.equal(await input.inputValue(), "14.123456");
  await input.fill("19");
  await ready();
  await check();
  await page.screenshot({ path: "whatif-mobile.jpg" });
  await page.goBack();
  await page.getByText("Estimated P(malignant)").waitFor();
  await page.getByRole("link", { name: "What-if analysis" }).click();
  await ready();
  assert.equal(await input.inputValue(), "14.123456");
  assert.deepEqual(errors, []);
  console.log(
    "PASS reset, undo, examples, latest analysis isolation and layout",
  );
} finally {
  await browser.close();
}
