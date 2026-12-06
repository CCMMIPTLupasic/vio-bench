import {chromium} from '/Users/higz/.local/share/paperclip-ops/paperclip-ui-src/node_modules/.pnpm/playwright@1.62.1/node_modules/playwright/index.mjs';
import fs from 'node:fs/promises';import assert from 'node:assert/strict';import path from 'node:path';
const root=path.resolve(path.dirname(new URL(import.meta.url).pathname),'../..'),out=root+'/results/m3ed-sparse-stereo-20261205',data=JSON.parse(await fs.readFile(out+'/analysis.json','utf8'));
const browser=await chromium.launch({headless:true,executablePath:'/Users/higz/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell'});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];page.on('pageerror',e=>errors.push(e.message));await page.route('**/*',r=>r.abort());await page.setContent(await fs.readFile(root+'/results/baseline-suite-20261127/report.html','utf8'),{waitUntil:'load'});
 const section=page.locator('#m3ed-sparse-stereo-20261205');await section.waitFor();const rows=section.locator('table').first().locator('tr');assert.equal(await rows.count(),data.runs.length+1);
 for(let i=0;i<data.runs.length;i++){const cells=await rows.nth(i+1).locator('td').allTextContents();assert.equal(cells[0],data.runs[i].variant);assert.equal(cells[1],data.runs[i].APE_m.toFixed(4));}
 await section.evaluate(n=>scrollTo(0,n.getBoundingClientRect().top+scrollY));await page.screenshot({path:out+'/preview-desktop.png'});await page.setViewportSize({width:390,height:844});
 const mobile=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}));assert(mobile.scrollWidth<=mobile.width+1);await page.screenshot({path:out+'/preview-mobile.png'});assert.deepEqual(errors,[]);
 const result={checked_UTC:new Date().toISOString(),fulls:data.runs.length,metricsMatchSource:true,mobile,errors,scope:'Local HTML,notPaperclip'};await fs.writeFile(out+'/preview.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{await browser.close();}
