import AxeBuilder from '@axe-core/playwright';
import { expect, Locator, Page, test } from '@playwright/test';
import { fakeBackend, openSet } from './fake-backend';

const noViolations = async (page: Page) => {
  const found = await new AxeBuilder({ page }).analyze();
  expect(found.violations.map((v) => [v.id, v.nodes.map((n) => n.html)])).toEqual([]);
};

const heading = (page: Page) => page.getByRole('heading', { level: 2 }).first();

/** Red, green and blue at some places, as parts of the picture area. */
async function pixels(page: Page, parts: number[]): Promise<number[][]> {
  const box = (await page.locator('phr-compare-viewer').boundingBox())!;
  const shot = await page.screenshot();
  return page.evaluate(
    async ([png, x, y, w, h, parts]) => {
      const img = new Image();
      img.src = `data:image/png;base64,${png}`;
      await img.decode();
      const canvas = new OffscreenCanvas(img.width, img.height).getContext('2d')!;
      canvas.drawImage(img, 0, 0);
      return parts.map((part) => [
        ...canvas.getImageData(x + w * part, y + h * 0.3, 1, 1).data.slice(0, 3),
      ]);
    },
    [shot.toString('base64'), box.x, box.y, box.width, box.height, parts] as const,
  );
}

/** What is shown in the left and the right half of the picture area. */
async function colors(page: Page): Promise<string[]> {
  return (await pixels(page, [0.3, 0.7])).map(([r, , b]) => {
    if (r + b < 30) return 'nothing';
    return r > b ? 'before' : 'after';
  });
}

/** Does the picture show the place that was there as `green`, up to some pixels? */
async function expectPlace(page: Page, green: number, parts: number[]): Promise<void> {
  await expect
    .poll(async () => (await pixels(page, parts)).every((p) => Math.abs(p[1] - green) < 8))
    .toBe(true);
}

/** Move the large picture a bit. Returns the green in its middle, beside the line. */
async function moveAside(page: Page): Promise<number> {
  const green = async () => (await pixels(page, [0.505]))[0][1];
  const before = await green();
  await page.locator('.openseadragon-canvas').first().focus();
  await page.keyboard.press('ArrowRight');
  await page.waitForTimeout(600); // longer than the animation
  const after = await green();
  expect(Math.abs(after - before)).toBeGreaterThan(20);
  return after;
}

test('start, run and stop', async ({ page }) => {
  await fakeBackend(page, 20, 0);
  await page.goto('index.html');
  await expect(page.getByRole('heading', { name: 'Open a set' })).toBeVisible();
  await noViolations(page);
  await page.getByRole('button', { name: 'Choose config.toml' }).click();
  await expect(page.getByText('No results yet')).toBeVisible();

  await page.evaluate(() => (window.fake.slowStart = true));
  await page.getByRole('button', { name: 'Restore' }).click();
  await expect(page.getByRole('status')).toHaveText('Starting');
  await expect(page.getByRole('button', { name: 'Restore' })).toBeHidden();
  await expect(page.getByRole('button', { name: 'Stop' })).toBeEnabled();
  await page.evaluate(() => (window.fake.slowStart = false));
  await expect(page.getByRole('progressbar')).toBeVisible();
  await page.evaluate(() => window.fake.finish(3));
  await page.getByRole('button', { name: '3 new pictures – Load' }).click();
  await expect(heading(page)).toHaveText('3 pictures');
  await expect(page.getByText('3 / 20')).toBeVisible();
  await noViolations(page);
  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(page.getByText('17 of 20 pictures wait for a result')).toBeVisible();
});

/** The first visible row of the list and how far it is from the upper edge. */
const firstVisible = (feed: Locator) =>
  feed.evaluate((list) => {
    const edge = list.getBoundingClientRect().top;
    const rows = [...list.querySelectorAll('article')].map((row) => {
      const box = row.getBoundingClientRect();
      return { id: row.dataset['id']!, top: Math.round(box.top - edge), bottom: box.bottom - edge };
    });
    const { id, top } = rows.filter((r) => r.bottom > 1).sort((x, y) => x.top - y.top)[0];
    return { id, top };
  });

for (const [place, part] of [
  ['the top', 0],
  ['the middle', 0.5],
  ['the end', 1],
] as const) {
  test(`new results do not move the list at ${place}`, async ({ page }) => {
    await fakeBackend(page, 2000, 1000);
    await openSet(page);
    await expect(heading(page)).toHaveText('1000 pictures');
    expect(await page.getByRole('article').count()).toBeLessThan(20);

    const feed = page.getByRole('feed');
    await feed.evaluate((e, part) => (e.scrollTop = e.scrollHeight * part + 30), part);
    await page.waitForTimeout(300);
    const before = await firstVisible(feed);
    await page.evaluate(() => window.fake.finish(500));
    await page.getByRole('button', { name: '500 new pictures – Load' }).click();
    await expect(heading(page)).toHaveText('1500 pictures');
    await page.waitForTimeout(300);
    expect(await firstVisible(feed)).toEqual(before);
  });
}

test('a row keeps its focus and its state while it is out of sight', async ({ page }) => {
  await fakeBackend(page, 2000, 2000);
  await openSet(page);
  const slider = page.locator('[data-id="p1"]').getByRole('slider');
  await slider.focus();
  await page.keyboard.press('ArrowRight');
  await page.getByRole('feed').evaluate((e) => (e.scrollTop = e.scrollHeight / 2));
  await expect(page.locator('[data-id="p1000"]')).toBeAttached();
  await expect(slider).toBeFocused();
  await expect(slider).toHaveAttribute('aria-valuenow', '52');
});

test('the list comes back to the picture that was open', async ({ page }) => {
  await fakeBackend(page, 2000, 2000);
  await openSet(page);
  await page.getByRole('feed').evaluate((e) => (e.scrollTop = e.scrollHeight / 2));
  const row = page.getByRole('article').nth(6);
  await expect(row).toBeAttached();
  const id = await row.getAttribute('data-id');
  await page
    .locator(`[data-id="${id}"]`)
    .getByRole('link', { name: /^Open large/ })
    .click();
  await page.getByRole('button', { name: 'Next picture' }).click();
  await page.getByRole('button', { name: 'Previous picture' }).click();
  await page.getByRole('link', { name: 'Back to the list' }).click();
  await expect(page.locator(`[data-id="${id}"]`)).toBeInViewport();
});

test('all compare modes show the same spot at the same size', async ({ page }) => {
  await fakeBackend(page, 5, 5);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  await expect.poll(() => colors(page)).toEqual(['before', 'after']);
  await noViolations(page);

  await page.getByRole('slider').focus();
  await page.keyboard.press('End');
  await expect.poll(() => colors(page)).toEqual(['before', 'before']);
  await page.keyboard.press('Home');
  await expect.poll(() => colors(page)).toEqual(['after', 'after']);

  await page.getByRole('button', { name: '100 %' }).click();
  const zoom = page.getByRole('status', { name: 'Size' });
  await expect(zoom).toHaveText('100 %');
  const place = await moveAside(page);
  await page.getByRole('radio', { name: 'Side by side' }).click();
  await expect.poll(() => colors(page)).toEqual(['before', 'after']);
  await expect(zoom).toHaveText('100 %');
  await expectPlace(page, place, [0.25, 0.75]);
  await noViolations(page);
  await page.getByRole('radio', { name: 'Flip' }).click();
  await expect.poll(() => colors(page)).toEqual(['after', 'after']);
  await page.getByRole('button', { name: 'Show before' }).click();
  await expect.poll(() => colors(page)).toEqual(['before', 'before']);
  await expect(zoom).toHaveText('100 %');
  await expectPlace(page, place, [0.505]);
});

test('the arrow keys move the picture, and it stays there in another mode', async ({ page }) => {
  await fakeBackend(page, 5, 5);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  await expect.poll(() => colors(page)).toEqual(['before', 'after']);
  await page.locator('.openseadragon-canvas').first().focus();
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowRight');
  await expect.poll(() => colors(page)).toEqual(['before', 'nothing']);
  await page.getByRole('radio', { name: 'Flip' }).click();
  await expect.poll(() => colors(page)).toEqual(['after', 'nothing']);
  await page.getByRole('button', { name: 'Fit' }).click();
  await expect.poll(() => colors(page)).toEqual(['after', 'after']);

  const size = page.getByRole('status', { name: 'Size' });
  await page.getByRole('button', { name: 'Smaller' }).click();
  await expect(size).toHaveText('17 %');
  await page.getByRole('radio', { name: 'Slider' }).click();
  await page.waitForTimeout(600);
  await expect(size).toHaveText('17 %');
});

test('a picture that could not be read is tried again when it is reported', async ({ page }) => {
  await fakeBackend(page, 5, 5);
  await openSet(page);
  await page.evaluate(() => (window.fake.missing = true));
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  await expect(page.getByText('no such file')).toBeVisible();
  await page.evaluate(() => {
    window.fake.missing = false;
    window.fake.report();
  });
  await expect.poll(() => colors(page), { timeout: 6000 }).toEqual(['before', 'after']);
});

test('side by side keeps one size when the window gets wider', async ({ page }) => {
  await page.setViewportSize({ width: 1000, height: 700 });
  await fakeBackend(page, 5, 5);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  await page.getByRole('radio', { name: 'Side by side' }).click();
  await page.getByRole('button', { name: '100 %' }).click();
  await expect(page.getByRole('status', { name: 'Size' })).toHaveText('100 %');
  await page.setViewportSize({ width: 1400, height: 700 });
  await page.waitForTimeout(600);
  await expect(page.getByRole('status', { name: 'Size' })).toHaveText('100 %');
  await expect.poll(() => colors(page)).toEqual(['before', 'after']);
  const green = (await pixels(page, [0.1, 0.18, 0.6, 0.68])).map((p) => p[1]);
  expect(Math.abs(green[0] - green[2])).toBeLessThan(8);
  expect(Math.abs(green[1] - green[3])).toBeLessThan(8);
});

test('a size chosen right after the mode stays on a slow PC', async ({ page }) => {
  await fakeBackend(page, 5, 5);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  await expect.poll(() => colors(page)).toEqual(['before', 'after']);
  const browser = await page.context().newCDPSession(page);
  await browser.send('Emulation.setCPUThrottlingRate', { rate: 6 });
  for (const wait of [0, 10, 20, 30]) {
    await page.getByRole('radio', { name: 'Slider' }).click();
    await page.getByRole('button', { name: 'Fit' }).click();
    await page.waitForTimeout(300);
    await page.evaluate((wait) => {
      const click = (text: string) =>
        [...document.querySelectorAll('button')]
          .find((b) => b.textContent.trim() === text)!
          .click();
      click('Side by side');
      setTimeout(() => click('100 %'), wait);
    }, wait);
    await page.waitForTimeout(600);
    await expect(page.getByRole('status', { name: 'Size' })).toHaveText('100 %');
  }
});

test('a run that leaves the open picture as it is does not move it', async ({ page }) => {
  await fakeBackend(page, 5, 5);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  await expect.poll(() => colors(page)).toEqual(['before', 'after']);
  await page.getByRole('button', { name: '100 %' }).click();
  const size = page.getByRole('status', { name: 'Size' });
  await expect(size).toHaveText('100 %');
  const place = await moveAside(page);
  await page.getByRole('button', { name: 'Restore' }).click();
  await page.evaluate(() => window.fake.report());
  await page.waitForTimeout(2500); // the page asks every second
  await expect(size).toHaveText('100 %');
  await expectPlace(page, place, [0.505]);
});

test('tiles that could not be read are loaded when the picture is reported again', async ({
  page,
}) => {
  await fakeBackend(page, 5, 5);
  await openSet(page);
  const gone = '**/tile/**';
  await page.route(gone, (route) => route.fulfill({ status: 404 }));
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  const alert = page.getByRole('alert');
  await expect(alert).toBeVisible();
  const size = page.getByRole('status', { name: 'Size' });
  await page.getByRole('button', { name: '100 %' }).click();
  await expect(size).toHaveText('100 %');
  await page.unroute(gone);
  await page.evaluate(() => window.fake.report());
  await expect.poll(() => colors(page), { timeout: 6000 }).toEqual(['before', 'after']);
  await expect(alert).toBeHidden();
  await expect(size).toHaveText('100 %');
});

test('many warnings do not hide the way to the large picture', async ({ page }) => {
  await fakeBackend(page, 5, 5, Array(30).fill('A warning about this picture'));
  await openSet(page);
  const row = page.getByRole('article').first();
  await expect(row.getByRole('group', { name: 'Warnings' })).toBeVisible();
  await noViolations(page);
  await row.getByRole('link', { name: /^Open large/ }).click({ timeout: 2000 });
  await expect(page.getByRole('link', { name: 'Back to the list' })).toBeVisible();
});

test('decide about pictures one after the other', async ({ page }) => {
  await fakeBackend(page, 3, 3);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  const title = page.getByRole('heading', { level: 2 });
  await expect(title).toHaveText('Box 0/0000.jpg');
  await expect(page.getByRole('button', { name: 'Decline' })).toBeDisabled();
  await page.getByLabel('What should change?').fill('too dark');
  await noViolations(page);

  // a comment belongs to its picture
  await page.getByRole('button', { name: 'Next picture' }).click();
  await expect(page.getByLabel('What should change?')).toHaveValue('');
  await page.getByRole('button', { name: 'Approve' }).click();
  await expect(title).toHaveText('Box 0/0002.jpg');
  await page.getByRole('button', { name: 'Use original' }).click();
  await expect(title).toHaveText('Box 0/0000.jpg');
  await expect(page.getByLabel('What should change?')).toHaveValue('too dark');
  await page.getByRole('button', { name: 'Decline' }).click();
  await expect(page.getByText('Rework')).toBeVisible();
  await expect(page.getByText('too dark')).toBeVisible();
  await expect(page.getByText('1 of 3 pictures wait for a result')).toBeVisible();
  await page.evaluate(() => window.fake.finish(0));
  await expect(page.getByText('All pictures are decided or failed')).toBeVisible();

  await page.getByRole('button', { name: 'Undo decision' }).click();
  await expect(page.getByText('1 to review')).toBeVisible();
  await page.getByRole('link', { name: 'Back to the list' }).click();
  await expect(page.getByRole('article').nth(1)).toContainText('Approved');
});

test('no picture is skipped when the user goes on before the verdict is saved', async ({
  page,
}) => {
  await fakeBackend(page, 4, 4);
  await openSet(page);
  await page
    .getByRole('link', { name: /^Open large/ })
    .first()
    .click();
  const title = page.getByRole('heading', { level: 2 });
  await expect(title).toHaveText('Box 0/0000.jpg');
  const release = await page.evaluateHandle(() => {
    let done!: () => void;
    window.fake.verdicts = new Promise((resolve) => (done = resolve));
    return done;
  });
  await page.getByRole('button', { name: 'Approve' }).click();
  await page.getByRole('button', { name: 'Next picture' }).click();
  await expect(title).toHaveText('Box 0/0001.jpg');
  await release.evaluate((save) => save());
  await expect(page.getByText('3 to review')).toBeVisible();
  await expect(title).toHaveText('Box 0/0001.jpg');
});

for (const mode of ['Slider', 'Side by side'])
  test(`nobody can approve a result before it is visible: ${mode}`, async ({ page }) => {
    await fakeBackend(page, 2, 2);
    await openSet(page);
    await page
      .getByRole('link', { name: /^Open large/ })
      .first()
      .click();
    const approve = page.getByRole('button', { name: 'Approve' });
    await expect(approve).toBeEnabled();
    await page.getByRole('radio', { name: mode }).click();
    let show!: () => void;
    const held = new Promise<void>((done) => (show = done));
    let asked = 0;
    await page.route('http://phr.localhost/tile/*/*/after/**', async (route) => {
      asked++;
      await held;
      await route.fallback();
    });
    await page.getByRole('button', { name: 'Next picture' }).click();
    await page.getByLabel('What should change?').fill('too dark');
    // the original is there, its result is not
    await expect.poll(() => colors(page)).toContain('before');
    await expect.poll(() => asked).toBeGreaterThan(0);
    await expect(approve).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Decline' })).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Use original' })).toBeEnabled();
    show();
    await expect(approve).toBeEnabled();
  });

test('a decision can be taken back when the result is gone', async ({ page }) => {
  await fakeBackend(page, 1, 1);
  await openSet(page);
  await page.getByRole('link', { name: /^Open large/ }).click();
  await page.evaluate(() =>
    window.fake.change('p0', { state: 'failed', error: 'no space', version: null, decided: true }),
  );
  await page.getByRole('button', { name: 'Undo decision' }).click();
  await expect(page.getByRole('button', { name: 'Undo decision' })).toBeHidden();
});
