import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "msedge", headless: true });
try {
  const page = await browser.newPage({ reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", (e) => {
    errors.push(e.message);
    console.log(e.message);
  });
  page.on("response", (r) => {
    if (r.status() >= 400) console.log(r.url(), r.status());
  });
  page.setDefaultTimeout(20000);
  const click = (t) => page.getByText(t, { exact: true }).first().click();
  const see = (t) => page.getByText(t, { exact: false }).first().waitFor();
  for (const width of [1440, 390, 900]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("http://127.0.0.1:8000/");
    await see("Start Analysis");
    await page.waitForTimeout(800);
    await page.screenshot({ path: "home" + width + ".jpg", quality: 78 });
    const check = async () => {
      await page.waitForTimeout(350);
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
        page.url(),
      );
    };
    await check();
    await click("Start Analysis");
    await click("Load Real Dataset Example");
    await see("865137");
    await check();
    const guide = page.locator(".cell-guide");
    await see("Educational illustration");
    await see("Not an actual tumor reconstruction");
    const measurements = page.locator(".fields input");
    const initial = await measurements.evaluateAll((nodes) =>
      nodes.map((node) => node.value),
    );
    await page.getByRole("button", { name: "Next characteristic" }).click();
    assert.equal(await guide.getAttribute("data-feature"), "texture_mean");
    await page.getByRole("button", { name: "Previous characteristic" }).click();
    assert.deepEqual(
      await measurements.evaluateAll((nodes) =>
        nodes.map((node) => node.value),
      ),
      initial,
    );
    assert.equal(
      await guide.evaluate(
        (node) => node.getAnimations({ subtree: true }).length,
      ),
      0,
    );
    const typed = [];
    if (width === 900) {
      const fields = page.locator(".fields input");
      for (let step = 0; step < 3; step++) {
        for (let i = 0; i < 10; i++) {
          const field = fields.nth(i);
          const entry = Number(await field.inputValue()).toFixed(8) + "370";
          typed.push(entry);
          await field.clear();
          await field.pressSequentially(entry);
          assert.equal(await field.inputValue(), entry);
        }
        if (step < 2) await click("Continue");
      }
      await click("Back");
      await click("Back");
      for (let step = 0; step < 3; step++) {
        assert.deepEqual(
          await fields.evaluateAll((inputs) =>
            inputs.map((input) => input.value),
          ),
          typed.slice(step * 10, step * 10 + 10),
        );
        if (step < 2) await click("Continue");
      }
    } else if (width === 1440) {
      const { stats } = await (
        await page.request.get("http://127.0.0.1:8000/api/dataset/summary")
      ).json();
      assert.equal(stats.length, 30);
      for (let i = 0; i < stats.length; i++) {
        const { Feature, min, max } = stats[i];
        const field = page.locator('input[name="' + Feature + '"]');
        assert.deepEqual(
          await field.evaluate((el) => [el.type, el.step, el.min]),
          ["number", "any", "0"],
        );
        await field.focus();
        assert.equal(await guide.getAttribute("data-feature"), Feature);
        const title = Feature.replace(/_(mean|se|worst)$/, "").replaceAll(
          "_",
          " ",
        );
        assert.equal(
          (await guide.locator("h3").innerText()).toLowerCase(),
          title,
        );
        assert.equal(
          (await guide.locator(".cell-overlay > *").count()) > 0,
          true,
        );
        const original = await field.inputValue();
        // Modal decimal places measured independently from wdbc.data.
        const places = [
          2, 2, 2, 1, 5, 5, 5, 5, 4, 5, 4, 3, 3, 2, 6, 5, 5, 5, 5, 6, 2, 2, 2,
          1, 4, 4, 4, 4, 4, 5,
        ][i];
        const manual = ((max + min) / 2).toFixed(8) + "3710";
        const expected = (
          BigInt(manual.replace(".", "")) +
          10n ** BigInt(12 - places)
        )
          .toString()
          .padStart(13, "0");
        const raised = expected.slice(0, -12) + "." + expected.slice(-12);
        await field.fill(manual);
        await field.blur();
        assert.equal(await field.inputValue(), manual);
        assert(await field.evaluate((el) => el.checkValidity()));
        await field.press("ArrowUp");
        assert.equal(await field.inputValue(), raised, Feature);
        await field.press("ArrowDown");
        assert.equal(await field.inputValue(), manual, Feature);
        const control = field.locator("..").getByRole("button");
        await control.last().click();
        assert.equal(await field.inputValue(), raised, Feature);
        await control.first().click();
        assert.equal(await field.inputValue(), manual, Feature);
        await field.fill(String(min));
        await field.press("ArrowDown");
        assert.equal(await field.inputValue(), String(min));
        await field.fill(String(max));
        await field.press("ArrowUp");
        assert.equal(await field.inputValue(), String(max));
        for (const value of [
          min,
          max,
          min + (max - min) / 3,
          min / 2,
          max * 1.01,
        ]) {
          await field.fill(String(value));
          assert.equal(
            await field.evaluate((el) => el.checkValidity()),
            value >= min && value <= max,
            Feature + " " + value,
          );
        }
        if (i === 0) {
          await click("Continue");
          await see("Outside range");
        }
        await field.fill(original);
        if (i === 9 || i === 19) await click("Continue");
      }
      console.log("PASS all 30 increments, manual decimals and ranges");
    } else {
      await click("Continue");
      await click("Continue");
    }
    const [response] = await Promise.all([
      page.waitForResponse("**/api/observations"),
      click("Run All Models"),
    ]);
    assert.equal(response.status(), 200);
    if (typed.length) {
      assert.deepEqual(
        response.request().postDataJSON().values,
        typed.map(Number),
      );
      console.log(
        "PASS all 30 typed values through Back, Continue and submission",
      );
    }
    await see("Estimated P(malignant)");
    await check();
    await click("Tumor segmentation");
    await see("Assigned cluster 0");
    await check();
    await click("Anomaly detection");
    await see("Below or at threshold");
    await check();
    for (const [name, target] of [
      ["Explainable AI", "Ante-hoc"],
      ["Evaluation", "Confusion matrix"],
      ["Training", "Train All Models"],
      ["Dataset", "Observations (569)"],
      ["Project", "Business understanding"],
    ]) {
      if (width < 1081)
        await page.getByRole("button", { name: "Menu" }).click();
      await page.locator("nav").getByText(name).click();
      await see(target);
      if (name === "Explainable AI") {
        await click("Local");
        await see("LIME-style");
      }
      if (name === "Dataset") {
        await page.getByPlaceholder("Search ID or value").fill("865137");
        await see("Observations (1)");
      }
      await check();
    }
    console.log("PASS", width);
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
