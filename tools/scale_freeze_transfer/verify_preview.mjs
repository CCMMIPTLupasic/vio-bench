import {chromium} from '/Users/higz/.local/share/paperclip-ops/paperclip-ui-src/node_modules/.pnpm/playwright@1.62.1/node_modules/playwright/index.mjs';
import fs from 'node:fs/promises';import assert from 'node:assert/strict';import path from 'node:path';
const root=path.resolve(path.dirname(new URL(import.meta.url).pathname),'../..'),out=root+'/results/scale-freeze-transfer-20261205',data=JSON.parse(await fs.readFile(out+'/summary.json','utf8'));
const browser=await chromium.launch({headless:true,executablePath:'/Users/higz/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell'});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.route('**/*',r=>r.abort());await page.setContent(await fs.readFile(root+'/results/baseline-suite-20261127/report.html','utf8'),{waitUntil:'load'});
 const section=page.locator('#scale-freeze-transfer-20261205');await section.waitFor();const rows=section.locator('table').first().locator('tr');assert.equal(await rows.count(),5);
 for(const [i,caseName] of ['park','garden','rosario','terrasentia'].entries()){
  const cells=await rows.nth(i+1).locator('td').allTextContents();assert.equal(cells[0],caseName);
  for(const [j,policy] of ['raw','g035_dynamic','g035_first_proposal','g035_freeze_after5'].entries())assert.equal(cells[j+1],data.runs.find(r=>r.case===caseName&&r.policy===policy).APE_m.toFixed(4));
 }
 assert.equal(await section.locator('svg').count(),8);await section.evaluate(n=>scrollTo(0,n.getBoundingClientRect().top+scrollY));await page.screenshot({path:out+'/preview-desktop.png'});
 const details=section.locator('details').first();await details.locator('summary').click();await details.scrollIntoViewIfNeeded();await page.screenshot({path:out+'/preview-figure.png'});
 await page.setViewportSize({width:390,height:844});const mobile=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}));assert(mobile.scrollWidth<=mobile.width+1);await page.screenshot({path:out+'/preview-mobile.png'});assert.deepEqual(errors,[]);
 const result={checked_UTC:new Date().toISOString(),replays:data.runs.length,metricsMatchSource:true,svgCount:8,mobile,errors,scope:'Local HTML,notPaperclip'};await fs.writeFile(out+'/preview.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{await browser.close();}
