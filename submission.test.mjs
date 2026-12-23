// This integration test saves one real held-out WDBC example through the form.
import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "msedge" });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 950 },
    reducedMotion: "reduce",
  });
  const port = Number(process.env.ONCOLENS_TEST_PORT || 8000);
  const base = `http://127.0.0.1:${port}`;
  const click = (t) => page.getByText(t, { exact: true }).first().click();
  const fmt = (v) => String(+v.toPrecision(5));
  const checkBars = async (index, values) => {
    const bars = page.locator(".bars").nth(index);
    await bars.waitFor();
    const actual = await bars
      .locator(":scope > div")
      .evaluateAll((rows) =>
        rows.map((el) => [
          el.firstElementChild.textContent,
          el.lastChild.textContent,
        ]),
      );
    const expected = Object.entries(values)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 10)
      .map(([k, v]) => [k, fmt(v)]);
    assert.deepEqual(actual, expected);
  };
  const sample = (
    await (await page.request.get(base + "/api/dataset/examples")).json()
  )[0];
  const reference = await (
    await page.request.post(base + "/api/explain", {
      data: { values: sample.values },
    })
  ).json();
  let writes = 0;
  page.on("request", (r) => {
    if (r.url().endsWith("/api/observations")) writes++;
  });
  await page.goto(base + "/#/analysis");
  await click("Load Real Dataset Example");
  await page.getByText(String(sample.id), { exact: false }).waitFor();
  await click("Continue");
  await click("Continue");
  const [response] = await Promise.all([
    page.waitForResponse("**/api/observations"),
    click("Run All Models"),
  ]);
  assert.equal(response.status(), 201);
  const { observation_id, ...output } = await response.json();
  console.log("Saved observation", observation_id);
  assert.deepEqual(output, reference);
  assert.deepEqual(response.request().postDataJSON().values, sample.values);
  await page
    .getByRole("heading", { name: output.label, exact: true })
    .waitFor();
  const probabilities = await page
    .locator(".metrics strong")
    .evaluateAll((nodes) => nodes.slice(0, 2).map((n) => n.textContent));
  const pct = (x) =>
    x > 0 && x < 0.00005
      ? "<0.01%"
      : x < 1 && x > 0.99995
        ? ">99.99%"
        : (x * 100).toFixed(2) + "%";
  assert.deepEqual(probabilities, [
    pct(output.probability),
    pct(1 - output.probability),
  ]);
  await checkBars(0, output.shap);
  await click("Tumor segmentation");
  await page.getByText("Assigned cluster " + output.group).waitFor();
  assert.deepEqual(
    await page.locator(".metrics strong").allTextContents(),
    output.distances.map(fmt),
  );
  await click("Anomaly detection");
  await page
    .getByText(output.flag ? "Flagged for review" : "Below or at threshold")
    .waitFor();
  assert.deepEqual(
    await page.locator(".metrics strong").allTextContents(),
    [output.score, output.threshold].map(fmt),
  );
  await checkBars(0, output.attr);
  await page.locator("nav").getByText("Explainable AI").click();
  await click("Local");
  await checkBars(0, output.lime);
  await checkBars(1, output.shap);
  await checkBars(2, output.attr);
  await page.locator("nav").getByText("What-if").click();
  await page.locator(".effects").waitFor();
  const [simulation] = await Promise.all([
    page.waitForResponse("**/api/explain"),
    page.locator("#radius_mean").fill("15.25"),
  ]);
  assert.equal(simulation.status(), 200);
  assert.equal(writes, 1);
  console.log(
    "PASS single submission, prediction displays, local explanations and What-if isolation",
  );
} finally {
  await browser.close();
}
