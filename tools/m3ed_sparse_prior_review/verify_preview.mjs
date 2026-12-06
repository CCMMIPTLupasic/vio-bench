import {chromium} from '/Users/higz/.local/share/paperclip-ops/paperclip-ui-src/node_modules/.pnpm/playwright@1.62.1/node_modules/playwright/index.mjs';
import fs from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';
const root=path.resolve(path.dirname(new URL(import.meta.url).pathname),'../..'),out=root+'/results/m3ed-sparse-prior-review-20261205';
const data=JSON.parse(await fs.readFile(out+'/evidence.json','utf8'));
const browser=await chromium.launch({headless:true,executablePath:'/Users/higz/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell'});
try{
 const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
 page.on('pageerror',error=>errors.push(error.message));await page.route('**/*',route=>route.abort());
 await page.setContent(await fs.readFile(root+'/results/baseline-suite-20261127/report.html','utf8'),{waitUntil:'load'});
 const section=page.locator('#m3ed-sparse-prior-review-20261205');await section.waitFor();
 assert.equal(await section.locator('svg').count(),1);
 const rows=section.locator('table').first().locator('tr');assert.equal(await rows.count(),6);
 const live=await rows.nth(1).textContent();assert(live.includes(data.live.control_APE_m.toFixed(3)));assert(live.includes(data.live.corrected_APE_m.toFixed(3)));
 assert((await section.textContent()).includes('новых прогонов нет'));
 assert.equal(await page.locator('#depth-mechanism-ablation-20261205 table').nth(1).locator('tr').count(),12);
 await section.evaluate(node=>scrollTo(0,node.getBoundingClientRect().top+scrollY));await page.screenshot({path:out+'/preview-desktop.png'});
 await page.setViewportSize({width:390,height:844});
 const mobile=await section.evaluate(node=>({documentWidth:document.documentElement.scrollWidth,viewport:innerWidth,sectionWidth:node.getBoundingClientRect().width,svgWidth:node.querySelector('svg').getBoundingClientRect().width}));
 assert(mobile.documentWidth<=mobile.viewport+1);assert(mobile.svgWidth<=mobile.sectionWidth+1);
 await page.screenshot({path:out+'/preview-mobile.png'});assert.deepEqual(errors,[]);
 const result={checked_UTC:new Date().toISOString(),evidenceRows:5,archived11FullRowsPreserved:true,metricTextMatchesSource:true,inlineDiagram:true,mobile,errors,scope:'Local HTML preview, no Paperclip access'};
 await fs.writeFile(out+'/preview.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result));
}finally{await browser.close();}
