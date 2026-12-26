// Browser companion to test_two_account_browser_pilot. Only loopback is allowed.
const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require('playwright');

async function main() {
  const [origin, file, url] = process.argv.slice(2);
  assert.match(origin, /^http:\/\/127\.0\.0\.1:\d+$/);
  const browser = await chromium.launch({
    channel: process.env.OSC_TEST_BROWSER_CHANNEL || undefined,
    headless: true, args: ['--disable-background-networking', '--disable-sync', '--disable-gpu'],
  });
  try {
    const context = await browser.newContext({ locale: 'id-ID', serviceWorkers: 'block' });
    const errors = [];
    await context.route('**/*', route => {
      if (new URL(route.request().url()).origin === origin) return route.continue();
      errors.push('Unexpected external request');
      return route.abort();
    });
    const page = await context.newPage();
    page.setDefaultTimeout(12000);
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (/violates the following Content Security Policy/i.test(message.text())) errors.push(message.text());
    });
    page.on('dialog', dialog => dialog.accept());
    async function checkLayout(name) {
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1), name);
      if (process.env.OSC_TEST_STUDIO_OUTPUT) {
        await page.screenshot({ path: path.join(process.env.OSC_TEST_STUDIO_OUTPUT, name + '.png'), fullPage: true });
      }
    }
    let previous;
    for (const owner of ['alice', 'bob']) {
      const upload = owner === 'alice';
      await page.setViewportSize(upload ? { width: 1366, height: 900 } : { width: 390, height: 844 });
      await page.goto(origin);
      await page.waitForSelector('#token');
      await checkLayout(owner + '-login');
      await page.fill('#token', owner[0].repeat(40));
      await page.click('#login button');
      await page.waitForSelector('#workspace');
      assert.equal(await page.textContent('#account'), owner);
      assert.equal(await page.textContent('#limits'),
        'MP4 · Maks. 512 MiB · ' + (upload ? '2 menit' : '90 detik'));
      assert.equal(await page.textContent('#balance'), '3 tersedia');
      assert.equal(await page.inputValue('#token'), '');
      assert.equal(await page.locator('#list button').count(), 0);
      assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
      if (previous) {
        const denied = await context.request.get(previous);
        assert.equal(denied.status(), 404);
      }
      await checkLayout(owner + '-form');
      await page.selectOption('#layout', 'gaming-split');
      assert.equal(await page.inputValue('#game-crop'), '1:1');
      assert.equal(await page.inputValue('#top-percent'), '35');
      assert.equal(await page.inputValue('#height-mode'), 'manual');
      assert.equal(await page.textContent('#gaming-share'), 'Facecam 35% · Gameplay 65%');
      await page.fill('#facecam', '10:10:80:60');
      await page.selectOption('#game-crop', '3:4');
      await page.fill('#top-percent', '50');
      assert.equal(await page.textContent('#gaming-share'), 'Facecam 50% · Gameplay 50%');
      await page.selectOption('#height-mode', 'auto');
      assert(await page.isDisabled('#top-percent'));
      await page.selectOption('#height-mode', 'manual');
      assert.equal(await page.inputValue('#top-percent'), '50');
      assert(await page.isEnabled('#top-percent'));
      await page.selectOption('#height-mode', 'auto');
      await checkLayout(owner + '-gaming');
      if (upload) {
        await page.setInputFiles('#file', file);
      } else {
        await page.check('input[value="16:9"]');
        assert(await page.locator('#gaming').isHidden());
        await page.click('#remote');
        await page.fill('#url', url);
      }
      await page.uncheck('#subtitles');
      const accepted = page.waitForResponse(r => r.url().endsWith('/api/v1/jobs') && r.status() === 202);
      await page.click('#submit');
      const options = (await accepted).request().postDataJSON();
      if (upload) {
        assert.equal(options.layout, 'gaming-split');
        assert.equal(options.facecam_roi, '10:10:80:60');
        assert.equal(options.game_crop, '3:4');
        assert.equal(options.top_ratio, 0.5);
        assert.equal(options.auto_facecam_height, true);
      } else {
        assert.equal(options.layout, undefined);
        assert.equal(options.auto_facecam_height, undefined);
      }
      await page.waitForSelector('#detail');
      await page.waitForFunction(() => document.querySelector('#badge').textContent === 'Selesai'
        || document.querySelector('#badge').textContent === 'Gagal', null, { timeout: 35000 });
      assert.equal(await page.textContent('#badge'), 'Selesai', await page.textContent('#problem'));
      await page.waitForFunction(() => document.querySelector('video')?.videoWidth > 0);
      const video = page.locator('video');
      assert.deepEqual(await video.evaluate(v => [v.videoWidth, v.videoHeight]),
        upload ? [180, 320] : [320, 180]);
      previous = await video.evaluate(element => element.currentSrc);
      assert(!previous.includes('token'));
      await video.evaluate(async element => { element.muted = true; await element.play(); });
      await page.waitForFunction(() => document.querySelector('video').currentTime > 0);
      await video.evaluate(element => element.pause());
      await checkLayout(owner + '-result');
      const download = page.waitForEvent('download');
      await page.click('a[download][href$="/video"]');
      await (await download).saveAs(path.join(path.dirname(file), owner + '.mp4'));
      await page.reload();
      await page.waitForSelector('#list button');
      assert.equal(await page.textContent('#usage'), '1 / 10 job');
      assert.equal(await page.textContent('#balance'), '2 tersedia');
      assert.equal(await page.textContent('#held'), '0 ditahan · 1 terpakai');
      assert.equal(await page.locator('#list button').count(), 1);
      await page.click('#list button');
      await page.waitForSelector('video');
      await page.click('#logout');
      await page.waitForSelector('#token');
      assert.equal((await context.request.get(previous)).status(), 401);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
