/* Synthetic UI tests only. No actual recorded DEV report is loaded. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');

(async () => {
  const output = '/tmp/ledgerpe-recorded-check';
  const synthetic = fs.readFileSync(path.join(output, 'ledgerpe-recorded-synthetic.js'));
  let includeSynthetic = false;
  const files = new Set(['index.html','examples.js','recorded.js','recorded-ui.js','recorded.css']);
  const server = http.createServer((req,res) => {
    const name = req.url === '/' ? 'index.html' : req.url.slice(1);
    if (!files.has(name)) {res.writeHead(404);res.end();return;}
    res.setHeader('Content-Type',name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html');
    res.end(name === 'recorded.js' && includeSynthetic ? synthetic : fs.readFileSync(path.join(__dirname,name)));
  });
  await new Promise(resolve => server.listen(0,'127.0.0.1',resolve));
  const origin = 'http://127.0.0.1:'+server.address().port;
  const browser = await chromium.launch({executablePath:'/usr/bin/chromium',headless:true,args:['--no-sandbox']});
  const checks = [];
  try {
    const empty = await browser.newPage();
    await empty.goto(origin);
    assert.equal(await empty.locator('#modePicker').isVisible(),false);
    await empty.close(); includeSynthetic = true;
    for (const width of [1440,390]) {
      const page = await browser.newPage({viewport:{width,height:1000},reducedMotion:'reduce'});
      const errors=[],external=[],failures=[];
      page.on('pageerror',e=>errors.push(e.message));
      page.on('request',r=>{if(!r.url().startsWith(origin+'/'))external.push(r.url());});
      page.on('response',r=>{if(r.status()>=400)failures.push(r.status());});
      await page.goto(origin);
      await page.locator('#recordedMode').focus();await page.keyboard.press('Enter');
      assert.equal(await page.locator('#workspace').isVisible(),false);
      const panel=page.locator('#recordedPanel');
      assert.match(await panel.textContent(),/not a live model/);
      assert.match(await panel.textContent(),/No parsed finish/);
      assert.equal(await panel.locator('[aria-label="Recorded model role"] button').count(),3);
      await page.locator('#replayNext').click();
      assert.match(await panel.textContent(),/1234567890123456789/);
      assert.match(await panel.textContent(),/Unverified \/ not observed: <img/);
      assert.match(await panel.textContent(),/Unsupported \/ unmatched or duplicate leg claims/);
      assert.match(await panel.textContent(),/unknown<img> · model confirmed 7 · model remaining 8/);
      assert.match(await panel.textContent(),/failed the fixed canonical rubric/);
      assert.equal(await panel.locator('img').count(),0);
      assert.equal(await page.evaluate(()=>Boolean(window.injected)),false);
      await panel.locator('.replay-citation').click();
      assert.equal(await page.evaluate(()=>document.activeElement.className),'replay-evidence');
      assert.equal(await panel.locator('.replay-evidence details').first().evaluate(e=>e.open),true);
      await panel.locator('[aria-label="Recorded model role"] button').nth(2).focus();
      await page.keyboard.press('Space');
      assert.match(await panel.textContent(),/No parsed finish/);
      assert.equal(await panel.locator('[aria-label="Recorded model role"] button').nth(2).getAttribute('aria-pressed'),'true');
      await panel.locator('[aria-label="Recorded incident flow"] button').nth(1).click();
      await page.locator('#replayNext').click();
      assert.match(await panel.textContent(),/\{broken JSON/);
      assert.match(await panel.textContent(),/Incomplete investigation · protocol_error/);
      assert.equal(await panel.locator('.replay-citation').count(),0);
      await panel.locator('[aria-label="Recorded incident flow"] button').nth(2).click();
      await page.locator('#replayNext').click();
      assert.match(await panel.textContent(),/No text response recorded/);
      assert.match(await panel.textContent(),/Incomplete investigation · URLError/);
      await page.locator('#replayReset').click();
      assert.match(await panel.textContent(),/0 \/ 1 recorded turns/);
      await panel.locator('[aria-label="Recorded incident flow"] button').first().click();
      await page.locator('#replayNext').click();
      assert((await page.evaluate(()=>document.documentElement.scrollWidth))<=width);
      assert.deepEqual(errors,[]);assert.deepEqual(external,[]);assert.deepEqual(failures,[]);
      await page.evaluate(()=>{document.activeElement.blur();window.scrollTo(0,0);});
      await page.screenshot({path:path.join(output,`synthetic-replay-${width}.png`),fullPage:true});
      await page.locator('#rulesMode').click();
      assert.equal(await page.locator('#workspace').isVisible(),true);
      checks.push({width,syntheticOnly:true,hiddenWithoutVerifiedData:true,allRoles:true,keyboard:true,unseenCitationNotLinked:true,modelTextInert:true,largeIntegerExact:true,failuresRetained:true,noExternalRequests:true,noOverflow:true});
      await page.close();
    }
  } finally {await browser.close();await new Promise(resolve=>server.close(resolve));}
  fs.writeFileSync(path.join(output,'browser-checks.json'),JSON.stringify({status:'passed',checks},null,2)+'\n');
  console.log(JSON.stringify({status:'passed',checks}));
})().catch(error=>{console.error(error);process.exitCode=1;});
