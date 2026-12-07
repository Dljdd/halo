/* Deferred actual-data UI audit. No fixture/report is opened until explicitly run.
 * Uses only existing Playwright/Chromium and a loopback-only static server.
 */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const http = require('node:http');
const assert = require('node:assert/strict');
const {chromium} = require('/opt/codex/runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const args = {};
for (let index=2;index<process.argv.length;index+=2) {
  const name = process.argv[index];
  assert(['--demo-root','--recorded','--sha256','--output'].includes(name),'Unknown option');
  assert(process.argv[index+1] && !Object.hasOwn(args,name),'Missing or duplicate option');
  args[name] = process.argv[index+1];
}
for (const name of ['--demo-root','--recorded','--sha256','--output']) assert(args[name],'Missing '+name);
assert(/^[a-f0-9]{64}$/.test(args['--sha256']),'Explicit recorded-file SHA256 required');
const digest = value => crypto.createHash('sha256').update(value).digest('hex');
const files = ['index.html','examples.js','recorded.js','recorded-ui.js','recorded.css'];
const root = path.resolve(args['--demo-root']), output=path.resolve(args['--output']);
assert(!fs.existsSync(output),'Use a fresh output directory; prior screenshots are retained');
for (const start of [process.cwd(),root]) {
 for (let parent=path.resolve(start);;parent=path.dirname(parent)) {
  if (fs.existsSync(path.join(parent,'.git'))) {
   const relative=path.relative(parent,output);
   assert(relative!=='' && (relative.startsWith('..'+path.sep)||relative==='..'||path.isAbsolute(relative)),'Output must be outside every checkout');
  }
  if(path.dirname(parent)===parent)break;
 }
}
assert.equal(fs.realpathSync(path.dirname(output)),path.dirname(output),'Output parent may not use symlinks');
const recorded = fs.readFileSync(args['--recorded']);
assert.equal(digest(recorded),args['--sha256'],'Recorded data differs from explicit reviewed pin');
const text = recorded.toString('utf8');
const prefix = 'window.ledgerPeRecorded = ';
assert(text.startsWith(prefix) && text.endsWith(';\n'),'Require generator-produced JSON assignment');
const data = JSON.parse(text.slice(prefix.length,-2)); // No JavaScript evaluation or model-code execution.
assert.equal(data.schema,1);assert.equal(data.kind,'reviewed_recorded_development_run');
assert.equal(data.verified,true);assert.equal(data.provenance.synthetic_unit_fixture,undefined);
assert.equal(data.provenance.seed,83001);
assert.equal(data.provenance.new_model_calls,0);assert.equal(data.provenance.test_or_canary_payloads_read,false);
assert(/^[a-f0-9]{64}$/.test(data.provenance.independent_review.sha256));
assert(/^[a-f0-9]{64}$/.test(data.provenance.dev_manifest_sha256));
assert.deepEqual(data.roles,['base','current','candidate']);
assert.deepEqual(data.examples.map(row=>row.case.flow),['onramp','offramp','swap']);
for (const role of data.roles) {
  const source=data.provenance.sources[role];
  assert.equal(typeof source.served_alias,'string');
  for (const field of ['report','serving_identity']) assert(/^[a-f0-9]{64}$/.test(source[field].sha256));
  if (role==='base') assert(/^[a-f0-9]{64}$/.test(source.base_weight_inventory.sha256));
  else assert(/^[a-f0-9]{64}$/.test(source.export_provenance_sha256));
}
const sources = Object.fromEntries(files.map(name=>[name,name==='recorded.js'?recorded:fs.readFileSync(path.join(root,name))]));
fs.mkdirSync(output);
const receipt = {status:'running',scope:'actual_recorded_development_UI_check_not_new_model_quality',
  recorded_sha256:args['--sha256'],dev_manifest_sha256:data.provenance.dev_manifest_sha256,
  independent_review_sha256:data.provenance.independent_review.sha256,
  source_sha256:Object.fromEntries(files.map(name=>[name,digest(sources[name])])),
  no_model_or_provider_calls:true,viewports:[],checks:[]};
let server,browser;
(async()=>{
 try {
  server=http.createServer((req,res)=>{
   const name=req.url==='/'?'index.html':req.url.slice(1);
   if (!Object.hasOwn(sources,name)) {res.writeHead(404);res.end();return;}
   res.setHeader('Content-Type',name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html');
   res.end(sources[name]);
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const origin='http://127.0.0.1:'+server.address().port;
  browser=await chromium.launch({executablePath:'/usr/bin/chromium',headless:true,args:['--no-sandbox']});
  for (const width of [1440,390]) {
   const page=await browser.newPage({viewport:{width,height:1000},reducedMotion:'reduce'});
   const errors=[],external=[],httpErrors=[];
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',req=>{if(!req.url().startsWith(origin+'/'))external.push(req.url());});
   page.on('response',res=>{if(res.status()>=400)httpErrors.push(res.status());});
   await page.goto(origin);
   await page.keyboard.press('Tab');assert.equal(await page.evaluate(()=>document.activeElement.id),'skip');
   await page.keyboard.press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'workspace');
   await page.locator('#recordedMode').focus();await page.keyboard.press('Enter');
   const panel=page.locator('#recordedPanel');
   assert.equal(await panel.isVisible(),true);assert.equal(await page.locator('#workspace').isVisible(),false);
   assert.match(await panel.locator('.recorded-notice').textContent(),/Actual saved requests and responses/);
   assert.match(await panel.locator('.recorded-notice').textContent(),/not an independent test/);
   assert.doesNotMatch(await panel.locator('.recorded-notice').textContent(),/Synthetic UI test fixture/);
   assert.equal(await panel.locator('[aria-label="Recorded incident flow"] button').count(),3);
   assert.equal(await panel.locator('[aria-label="Recorded model role"] button').count(),3);
   for (let flowIndex=0;flowIndex<3;flowIndex++) {
    const example=data.examples[flowIndex];
    for (let roleIndex=0;roleIndex<3;roleIndex++) {
     const role=data.roles[roleIndex], item=example.roles[role];
     await panel.locator('[aria-label="Recorded incident flow"] button').nth(flowIndex).click();
     await panel.locator('[aria-label="Recorded model role"] button').nth(roleIndex).focus();
     await page.keyboard.press('Space');
     assert.equal(await panel.locator('[aria-label="Recorded model role"] button').nth(roleIndex).getAttribute('aria-pressed'),'true');
     assert.match(await panel.textContent(),/No parsed finish action revealed/);
     assert.equal(await panel.locator('.replay-citation').count(),0);
     assert((await panel.textContent()).includes('Alias: '+data.provenance.sources[role].served_alias));
     const observed=new Map(example.case.initial_evidence.map(e=>[e.evidence_id,e]));
     let diagnosis=null;
     for (let turn=0;turn<item.steps.length;turn++) {
      const stage=item.steps[turn];
      await page.locator('#replayNext').click();
      const raw=stage.request.response===null?'(No text response recorded)':stage.request.response;
      assert.equal(await panel.locator('.replay-raw').nth(turn).textContent(),raw,'Raw model response was changed');
      stage.observations.forEach(observation=>observation.evidence.forEach(e=>observed.set(e.evidence_id,e)));
      if (stage.diagnosis) diagnosis=stage.diagnosis;
      if (stage.failure) assert((await panel.textContent()).includes('Recorded failure: '+stage.failure.kind));
      // Every original request remains available, without interpreting its model text as markup.
      const requestDetails=panel.locator('details').filter({has:page.locator('summary',{hasText:'Exact request messages and parameters'})});
      assert.deepEqual(JSON.parse(await requestDetails.nth(turn).locator('pre').textContent()),stage.request);
     }
     assert.equal(await page.locator('#replayNext').isDisabled(),true);
     const observationDetails=panel.locator('details').filter({has:page.locator('summary',{hasText:'Actual lookup observation'})});
     const expectedObservations=item.steps.filter(stage=>stage.observations.length).map(stage=>stage.observations);
     const displayedObservations=await observationDetails.locator('pre').allTextContents();
     assert.deepEqual(displayedObservations.map(value=>JSON.parse(value)),expectedObservations,'Lookup observation was changed');
     const auditDetails=panel.locator('details').filter({has:page.locator('summary',{hasText:'Original canonical audit fields'})});
     assert.deepEqual(JSON.parse(await auditDetails.locator('pre').textContent()),item.audit,'Canonical audit was changed');
     const pageText=await panel.textContent();
     if (!item.audit.completed) assert(pageText.includes('Incomplete investigation · '+item.audit.failure.kind));
     for (let legIndex=0;legIndex<example.case.legs.length;legIndex++) {
      const leg=example.case.legs[legIndex];
      const claim=diagnosis && diagnosis.settlements.find(balance=>balance.leg_id===leg.leg_id);
      const net=leg.amount_minor-leg.fee_minor;
      const expected=[Number.isSafeInteger(net)?new Intl.NumberFormat('en-US').format(net):String(net),claim?String(claim.confirmed_minor):'Not reported',claim?String(claim.remaining_minor):'Not reported'];
      assert.deepEqual(await panel.locator('.replay-amount').nth(legIndex).locator('b').allTextContents(),expected,'Structured balances changed or were repaired');
     }
     if (diagnosis) {
      assert(pageText.includes(diagnosis.rationale));
      for (const balance of diagnosis.settlements) {
       assert(pageText.includes(String(balance.confirmed_minor)),'Model confirmed amount disappeared');
       assert(pageText.includes(String(balance.remaining_minor)),'Model remaining amount disappeared');
       if (!example.case.legs.some(leg=>leg.leg_id===balance.leg_id)) {
        const unsupported=panel.locator('.replay-audit').filter({hasText:'Unsupported / unmatched or duplicate leg claims'});
        assert((await unsupported.textContent()).includes(balance.leg_id+' · model confirmed '+balance.confirmed_minor+' · model remaining '+balance.remaining_minor));
       }
      }
      const verified=diagnosis.evidence_ids.filter(id=>observed.has(id));
      const unknown=diagnosis.evidence_ids.filter(id=>!observed.has(id));
      assert.deepEqual(await panel.locator('.replay-citation').allTextContents(),verified);
      assert.deepEqual(await panel.locator('.replay-unverified').allTextContents(),unknown.map(id=>'Unverified / not observed: '+id));
      for (let index=0;index<verified.length;index++) {
       await panel.locator('.replay-citation').nth(index).click();
       assert.equal(await page.evaluate(()=>document.activeElement.className),'replay-evidence');
       assert((await page.evaluate(()=>document.activeElement.textContent)).includes(verified[index]));
       assert.equal(await page.evaluate(()=>document.activeElement.querySelector('details').open),true);
      }
     } else assert.equal(await panel.locator('.replay-citation').count(),0);
     assert.equal(await panel.locator('img,iframe,object,embed,script').count(),0,'Model text created active markup');
     assert((await page.evaluate(()=>document.documentElement.scrollWidth))<=width,'Horizontal overflow');
     await page.evaluate(()=>{document.activeElement.blur();window.scrollTo(0,0);});
     await page.screenshot({path:path.join(output,`actual-replay-${width}-${example.case.flow}-${role}.png`),fullPage:true});
     receipt.checks.push({width,flow:example.case.flow,role,turns:item.steps.length,raw_responses_preserved:true,
       canonical_audit_preserved:true,observed_citation_links_only:true,model_claims_unmodified:true,keyboard:true});
     await page.locator('#replayReset').click();
     assert.match(await panel.textContent(),/No parsed finish action revealed/);
     assert.equal(await panel.locator('.replay-raw').count(),0);
     assert.equal(await panel.locator('.replay-citation').count(),0);
    }
   }
   await page.locator('#rulesMode').click();assert.equal(await page.locator('#workspace').isVisible(),true);
   assert.deepEqual(errors,[]);assert.deepEqual(external,[]);assert.deepEqual(httpErrors,[]);
   receipt.viewports.push({width,flow_role_combinations:9,no_external_requests:true,no_page_errors:true,no_http_errors:true});
   await page.close();
  }
  receipt.status='passed';
 } catch(error) {receipt.status='failed';receipt.failure_type=error.name;throw error;}
 finally {
  if(browser)await browser.close();if(server)await new Promise(resolve=>server.close(resolve));
  fs.writeFileSync(path.join(output,'actual-replay-browser-checks.json'),JSON.stringify(receipt,null,2)+'\n');
 }
 console.log(JSON.stringify({status:receipt.status,checks:receipt.checks.length,output}));
})().catch(error=>{console.error(error);process.exitCode=1;});
