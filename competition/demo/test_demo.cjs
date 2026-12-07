/* Offline browser interaction checks; use the installed Playwright and Chromium. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');

(async () => {
 const output = process.env.LEDGERPE_DEMO_CHECK_OUTPUT || '/tmp/ledgerpe-demo-check';
 fs.mkdirSync(output, {recursive:true});
 const server=http.createServer((req,res)=>{const name=req.url==='/'?'index.html':req.url.slice(1);if(!['index.html','examples.js','recorded.js','recorded-ui.js','recorded.css'].includes(name)){res.writeHead(404);res.end();return;}res.setHeader('Content-Type',name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html');res.end(fs.readFileSync(path.join(__dirname,name)));});
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const origin='http://127.0.0.1:'+server.address().port;
 const browser = await chromium.launch({executablePath:'/usr/bin/chromium',headless:true,args:['--no-sandbox']});
 const checks=[];
 try {
  for (const width of [1440,390]) {
   const page = await browser.newPage({viewport:{width,height:1000},reducedMotion:'reduce'});
   const errors=[],external=[];
   page.on('pageerror',error=>errors.push(error.message));
   page.on('request',request=>{if(!request.url().startsWith(origin))external.push(request.url());});
   await page.goto(origin+'/');
   await page.waitForSelector('[data-case="0"][aria-pressed="true"]');
   await page.keyboard.press('Tab');assert.equal(await page.evaluate(()=>document.activeElement.id),'skip');
   await page.keyboard.press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'workspace');
   assert.equal(await page.locator('#decisionStatus').textContent(),'Waiting for evidence');
   assert.match(await page.locator('#budget').textContent(),/^0 of 2/);
   assert.match(await page.locator('#legs').textContent(),/Unknown/);
   await page.locator('#nextLookup').click();
   assert.equal(await page.locator('#decisionStatus').textContent(),'Settled');
   assert.equal(await page.locator('#nextLookup').isDisabled(),true);
   const first=await page.evaluate(()=>window.ledgerPeDemo.examples[0]);
   const balance=first.stages.at(-1).diagnosis.settlements[0];
   assert.equal(balance.remaining_minor,0);
   assert.match(await page.locator('#legs').textContent(),new RegExp(new Intl.NumberFormat('en-US').format(balance.confirmed_minor)));
   await page.locator('.cite').first().click();
   assert.equal(await page.locator('.event.cited details').evaluate(e=>e.open),true);
   const cited=await page.locator('.event.cited').getAttribute('id');
   assert(first.stages.at(-1).diagnosis.evidence_ids.some(id=>cited==='evidence-'+id));
   // Native keyboard activation changes case and clears the previous case's evidence/decision.
   await page.locator('[data-case="1"]').focus();await page.keyboard.press('Space');
   assert.equal(await page.locator('[data-case="1"]').getAttribute('aria-pressed'),'true');
   assert.equal(await page.locator('#decisionStatus').textContent(),'Waiting for evidence');
   await page.locator('#nextLookup').click();
   assert.equal(await page.locator('#decisionStatus').textContent(),'In flight');
   const payout=await page.evaluate(()=>window.ledgerPeDemo.examples[1]);
   const amount=payout.stages.at(-1).diagnosis.settlements[0];
   assert(amount.confirmed_minor>0 && amount.remaining_minor>0);
   assert.equal(amount.confirmed_minor+amount.remaining_minor,payout.case.legs[0].amount_minor-payout.case.legs[0].fee_minor);
   await page.locator('[data-case="2"]').click();
   assert.equal(await page.locator('[data-leg]').count(),2);
   await page.locator('#nextLookup').click();
   assert.equal(await page.locator('#decisionStatus').textContent(),'Waiting for evidence');
   assert.equal(await page.locator('.cite').count(),0);
   await page.locator('#nextLookup').click();
   assert.equal(await page.locator('#decisionStatus').textContent(),'In flight');
   assert.match(await page.locator('#budget').textContent(),/^2 of 2 lookups used · 0 remaining/);
   assert.equal(await page.locator('#nextLookup').isDisabled(),true);
   assert.match(await page.locator('[data-leg]').nth(1).textContent(),/Unknown/);
   assert.match(await page.locator('#checks').textContent(),/1 \/ 2/);
   await page.locator('#reset').click();
   assert.equal(await page.locator('.cite').count(),0);
   assert.match(await page.locator('#budget').textContent(),/^0 of 2/);
   await page.locator('[data-case="0"]').click();await page.locator('#nextLookup').click();
   assert.equal(await page.locator('h1').count(),1);
   const documentWidth=await page.evaluate(()=>document.documentElement.scrollWidth);
   assert(documentWidth<=width,`Horizontal overflow ${documentWidth}>${width}`);
   assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
   await page.screenshot({path:path.join(output,`demo-${width}.png`),fullPage:true});
   checks.push({width,documentWidth,keyboard:true,threeFlows:true,lookupBudget:true,unknownIsNotZero:true,citationsObserved:true,reset:true,externalRequests:0,pageErrors:0});
   await page.close();
  }
 } finally {await browser.close();await new Promise(resolve=>server.close(resolve));}
 fs.writeFileSync(path.join(output,'checks.json'),JSON.stringify({status:'passed',checks},null,2)+'\n');
 console.log(JSON.stringify({status:'passed',output,checks}));
})().catch(error=>{console.error(error);process.exitCode=1;});
