import { expect, type Page, test } from "@playwright/test";

// The whole stack in a browser: sign-in, questions answered with evidence, scope,
// clarification, proposal review, the admin queue, anomalies and sign-out.
// Expected amounts come from the synthetic scenarios (finops_agent/synthetic).

async function signIn(page: Page, user: string) {
  await page.goto("/");
  await page.getByLabel("Demo user").selectOption(user);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.getByText("Signed in as")).toContainText(user);
}

/** Send a message and wait for its answer: the composer is usable again. */
async function ask(page: Page, question: string) {
  const answers = page.locator(".message.assistant");
  const before = await answers.count();
  await page.getByLabel("Message").fill(question);
  await page.getByRole("button", { name: "Send" }).click();
  await expect(answers).toHaveCount(before + 1, { timeout: 60_000 });
  return answers.last();
}

test("a project owner's question is answered with an amount, its basis and evidence", async ({
  page,
}) => {
  await signIn(page, "omar.lim");
  const answer = await ask(page, "How much did PRJ-0102 spend in May 2026?");

  await expect(answer).toContainText("SGD 83,100.00");
  await expect(answer).toContainText("amortized basis (effective cost)");
  await expect(answer).toContainText(/\[fact-[0-9a-f]{8}-01\]/);
  await expect(answer).toContainText("Data through (latest closed month)");

  // The evidence panel lists the cited fact and the tool calls behind it.
  await answer.locator("details.evidence summary").click();
  await expect(answer.locator("details.evidence")).toContainText("query_cost");
});

test("a project outside the caller's scope is not shown, and no amount leaks", async ({
  page,
}) => {
  await signIn(page, "omar.lim");
  const answer = await ask(page, "How much did PRJ-0101 spend in May 2026?");

  await expect(answer).toContainText("No project you can access matches 'PRJ-0101'");
  await expect(answer).not.toContainText("SGD");
});

test("a name shared by two projects asks which one, then answers for the one picked", async ({
  page,
}) => {
  await signIn(page, "ada.admin");
  const question = await ask(page, "How much did Patient Portal Platform spend in May 2026?");
  await expect(question).toContainText("2 projects match 'Patient Portal Platform'");

  const answers = page.locator(".message.assistant");
  await page.getByRole("button", { name: /PRJ-0102 · Patient Portal Platform/ }).click();
  await expect(answers).toHaveCount(2, { timeout: 60_000 });
  await expect(answers.last()).toContainText("Patient Portal Platform (PRJ-0102)");
  await expect(answers.last()).toContainText("SGD 83,100.00");
});

test("an optimization draft is reviewed by a person and only then raised as a ticket", async ({
  page,
}) => {
  await signIn(page, "ravi.kumar");
  await ask(page, "How can we save money on PRJ-0103?");

  const review = page.getByRole("region", { name: "Review" });
  await expect(review).toContainText("Nothing has been raised yet");
  await expect(review).toContainText("SGD 606.60");
  await expect(review).toContainText("POL-OPS-005");

  const answers = page.locator(".message.assistant");
  const before = await answers.count();
  await review.getByRole("button", { name: "Submit and raise the ticket" }).click();
  await expect(answers).toHaveCount(before + 1, { timeout: 60_000 });
  await expect(answers.last()).toContainText(/Ticket OPS-\d+ raised for PRO-/);
  await expect(page.getByRole("region", { name: "Review" })).toHaveCount(0);
});

test("only an admin sees the quality review queue", async ({ page }) => {
  await signIn(page, "omar.lim");
  await expect(page.getByRole("button", { name: "Anomalies" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Quality review" })).toHaveCount(0);
  await page.getByRole("button", { name: "Sign out" }).click();

  await signIn(page, "ada.admin");
  await page.getByRole("button", { name: "Quality review" }).click();
  await expect(page.getByRole("region", { name: "Quality review" })).toBeVisible();
});

test("an anomaly found by the daily job can be acknowledged", async ({ page }) => {
  await signIn(page, "ada.admin");
  const button = page.getByRole("button", { name: /^Anomalies \(\d+\)$/ });
  await expect(button).toBeVisible();
  const count = Number((await button.innerText()).match(/\((\d+)\)/)![1]);
  await button.click();

  // The planted credit scenario: +SGD 4,800 over the 3-month median, all of it a credit.
  const card = page.locator("article.card", { hasText: "PRJ-0105 · all services" });
  await expect(card).toContainText("+SGD 4800.00");
  await expect(card).toContainText(/credit/i);
  await card.getByRole("button", { name: "Acknowledge" }).click();
  await expect(page.locator("article.card", { hasText: "PRJ-0105 · all services" })).toHaveCount(0);
  // The count beside the button (shown outside the anomalies page) goes down by one.
  await page.getByRole("button", { name: "Back to questions" }).click();
  const remaining = count > 1 ? `Anomalies (${count - 1})` : "Anomalies";
  await expect(page.getByRole("button", { name: remaining, exact: true })).toBeVisible();
});

test("a user with no grants is refused without data", async ({ page }) => {
  await signIn(page, "nora.new");
  const answer = await ask(page, "How much did PRJ-0102 spend in May 2026?");
  await expect(answer).not.toContainText("SGD");
});

test("signing out forgets the session, also after a reload", async ({ page }) => {
  await signIn(page, "fiona.tan");
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByLabel("Demo user")).toBeVisible();
  await page.reload();
  await expect(page.getByLabel("Demo user")).toBeVisible();
  await expect(page.getByText("Signed in as")).toHaveCount(0);
});

test("the UI works under the content security policy, with no violation", async ({ page }) => {
  const violations: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error" && /Content Security Policy|Refused to/i.test(message.text())) {
      violations.push(message.text());
    }
  });
  const response = await page.goto("/");
  expect(response?.headers()["content-security-policy"]).toContain("script-src 'self'");

  await signIn(page, "ada.admin");
  const answer = await ask(page, "How much did PRJ-0102 spend in May 2026?");
  await answer.locator("details.evidence summary").click();
  await page.getByRole("button", { name: /^Anomalies/ }).click();
  await expect(page.getByRole("region", { name: "Anomalies" })).toBeVisible();
  await page.getByRole("button", { name: "Back to questions" }).click();
  await page.getByRole("button", { name: "Quality review" }).click();
  await expect(page.getByRole("region", { name: "Quality review" })).toBeVisible();
  expect(violations).toEqual([]);
});
