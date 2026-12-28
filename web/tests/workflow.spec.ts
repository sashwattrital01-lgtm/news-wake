import { test, expect } from "@playwright/test";
test("Read the last measured time", async ({ page }) => {
  await page.goto("/");
  const clock = page.getByTestId("cursor");
  const prev = await clock.textContent();
  await page.getByLabel("Inspect time").press("End");
  await expect(clock).not.toHaveText(prev!);
});
