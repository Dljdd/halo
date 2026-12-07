/* Synthetic recorded UI arithmetic checks; never opens recorded.js or actual reports. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');

(async () => {
  const output = process.env.LEDGERPE_ARITHMETIC_CHECK_OUTPUT || '/tmp/ledgerpe-replay-arithmetic-check';
  assert(!fs.existsSync(output),'Use a fresh output directory');
  fs.mkdirSync(output);
  const legs = ['correct','wrong','missing','large-model','large-contract','duplicate'].map(id=>({leg_id:id,amount_minor:110,fee_minor:10,asset:'TEST',network:'fictional'}));
  legs[4].amount_minor=9007199254740992;legs[4].fee_minor=0;
  const settlements = [
    {leg_id:'correct',confirmed_minor:'40',remaining_minor:'60'},
    {leg_id:'wrong',confirmed_minor:'90',remaining_minor:'20'},
    {leg_id:'large-model',confirmed_minor:'9007199254740993',remaining_minor:'0'},
    {leg_id:'large-contract',confirmed_minor:'9007199254740992',remaining_minor:'0'},
    {leg_id:'duplicate',confirmed_minor:'40',remaining_minor:'60'},
    {leg_id:'duplicate',confirmed_minor:'50',remaining_minor:'50'},
    {leg_id:'unknown-leg',confirmed_minor:'7',remaining_minor:'8'}
  ];
  const diagnosis={disposition:'unresolved',next_action:'escalate',rationale:'Synthetic arithmetic UI fixture; not a model result.',evidence_ids:[],settlements};
  const raw='Synthetic raw response retained exactly: 9007199254740993';
  const audit={completed:true,task_success:false,failure:null,synthetic_unit_test:true};
  const entry={audit,steps:[{request:{request_index:1,response:raw},observations:[],diagnosis,lookups_used:0,budget_violations:0}]};
  const data={schema:1,kind:'reviewed_recorded_development_run',verified:true,roles:['base','current','candidate'],criterion:'Synthetic unit test only',
    provenance:{seed:83001,synthetic_unit_fixture:true,sources:Object.fromEntries(['base','current','candidate'].map(role=>[role,{served_alias:'synthetic-only'}]))},
    examples:['onramp','offramp','swap'].map(flow=>({case:{flow,case_id:'synthetic-'+flow,order_id:'synthetic',legs,initial_evidence:[],lookup_budget:2},roles:{base:entry,current:entry,candidate:entry}}))};
  const synthetic=Buffer.from('window.ledgerPeRecorded = '+JSON.stringify(data)+';\n');
  const files=new Set(['index.html','examples.js','recorded.js','recorded-ui.js','recorded.css']);
  const server=http.createServer((req,res)=>{
    const name=req.url==='/'?'index.html':req.url.slice(1);
    if(!files.has(name)){res.writeHead(404);res.end();return;}
    res.setHeader('Content-Type',name.endsWith('.js')?'text/javascript':name.endsWith('.css')?'text/css':'text/html');
    res.end(name==='recorded.js'?synthetic:fs.readFileSync(path.join(__dirname,name)));
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const origin='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({executablePath:'/usr/bin/chromium',headless:true,args:['--no-sandbox']});
  const checks=[];
  try {
    for(const width of [1440,390]) {
      const page=await browser.newPage({viewport:{width,height:1000},reducedMotion:'reduce'});
      const errors=[],external=[];
      page.on('pageerror',error=>errors.push(error.message));
      page.on('request',request=>{if(!request.url().startsWith(origin+'/'))external.push(request.url());});
      await page.goto(origin);
      await page.locator('#recordedMode').click();
      const panel=page.locator('#recordedPanel');
      assert.match(await panel.textContent(),/Synthetic UI test fixture/);
      assert.deepEqual(await panel.locator('.replay-arithmetic').evaluateAll(nodes=>nodes.map(node=>node.dataset.arithmetic)),Array(6).fill('unchecked'));
      await page.locator('#replayNext').focus();await page.keyboard.press('Space');
      const flags=panel.locator('.replay-arithmetic');
      assert.deepEqual(await flags.evaluateAll(nodes=>nodes.map(node=>node.dataset.arithmetic)),['consistent','inconsistent','unchecked','inconsistent','unchecked','unchecked']);
      assert.match(await flags.nth(0).textContent(),/reported amounts sum to contract net/);
      assert.match(await flags.nth(1).textContent(),/do not sum to contract net \(110 reported; 100 contract\)/);
      assert.match(await flags.nth(2).textContent(),/no model balance reported/);
      assert.match(await flags.nth(3).textContent(),/9007199254740993 reported; 100 contract/);
      assert.match(await flags.nth(4).textContent(),/contract amounts exceed exact display precision/);
      assert.match(await flags.nth(5).textContent(),/duplicate model balances/);
      assert.equal(await panel.locator('.replay-amount').nth(3).locator('b').nth(1).textContent(),'9007199254740993');
      assert.equal(await panel.locator('.replay-raw').textContent(),raw);
      assert.match(await panel.textContent(),/unknown-leg · model confirmed 7 · model remaining 8/);
      const auditDetails=panel.locator('details').filter({has:page.locator('summary',{hasText:'Original canonical audit fields'})});
      assert.deepEqual(JSON.parse(await auditDetails.locator('pre').textContent()),audit);
      assert.match(await panel.textContent(),/They do not establish evidence support or model accuracy/);
      assert.match(await panel.textContent(),/failed the fixed canonical rubric/);
      assert((await page.evaluate(()=>document.documentElement.scrollWidth))<=width);
      assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
      await page.evaluate(()=>{document.activeElement.blur();window.scrollTo(0,0);});
      await page.screenshot({path:path.join(output,`arithmetic-synthetic-${width}.png`),fullPage:true});
      await page.locator('#replayReset').click();
      assert.deepEqual(await flags.evaluateAll(nodes=>nodes.map(node=>node.dataset.arithmetic)),Array(6).fill('unchecked'));
      checks.push({width,syntheticOnly:true,correctSum:true,incorrectSum:true,missingUnchecked:true,exactLargeInteger:true,unsafeContractUnchecked:true,duplicateUnchecked:true,unknownClaimsPreserved:true,rawAndAuditUnchanged:true,keyboard:true,noExternalRequests:true,noOverflow:true});
      await page.close();
    }
  } finally {await browser.close();await new Promise(resolve=>server.close(resolve));}
  fs.writeFileSync(path.join(output,'checks.json'),JSON.stringify({status:'passed',checks},null,2)+'\n');
  console.log(JSON.stringify({status:'passed',output,checks}));
})().catch(error=>{console.error(error);process.exitCode=1;});
