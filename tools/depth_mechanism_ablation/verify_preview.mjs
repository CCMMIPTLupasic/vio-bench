import {chromium} from '/Users/higz/.local/share/paperclip-ops/paperclip-ui-src/node_modules/.pnpm/playwright@1.62.1/node_modules/playwright/index.mjs';
import fs from 'node:fs/promises';
import assert from 'node:assert/strict';
import path from 'node:path';
const root=path.resolve(path.dirname(new URL(import.meta.url).pathname),'../..');
const out=path.join(root,'results/depth-mechanism-ablation-20261205');
const source=JSON.parse(await fs.readFile(out+'/analysis.json','utf8'));
const browser=await chromium.launch({headless:true,executablePath:'/Users/higz/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell'});
try {
 const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
 page.on('pageerror',error=>errors.push(error.message));
 await page.route('**/*',route=>route.abort());
 await page.setContent(await fs.readFile(root+'/results/baseline-suite-20261127/report.html','utf8'),{waitUntil:'load'});
 const section=page.locator('#depth-mechanism-ablation-20261205');
 await section.waitFor();
 const table=section.locator('table').nth(source.input_audit?1:0);
 const rows=table.locator('tr');assert.equal(await rows.count(),source.runs.length+1);
 for(let i=0;i<source.runs.length;i++) {
  const cells=await rows.nth(i+1).locator('td').allTextContents(),run=source.runs[i];
  assert.equal(cells[0],run.case+'/'+run.variant);assert.equal(cells[1],run.APE_common_m.toFixed(4));
  assert.equal(cells[2],String(run.GT_common));assert.equal(cells[4],run.emitted_frames+'/'+run.input_frames);
 }
 assert.equal(await section.locator('svg').count(),2);
 const temporal=section.locator('details').filter({has:page.locator('summary', {hasText:'Траектории и ошибка во времени'})});
 await temporal.locator('summary').click();assert(await temporal.evaluate(node=>node.open));
 await section.scrollIntoViewIfNeeded();await page.screenshot({path:out+'/preview-desktop.png'});
 await page.setViewportSize({width:390,height:844});
 const mobile=await section.evaluate(node=>({documentWidth:document.documentElement.scrollWidth,viewport:innerWidth,sectionWidth:node.getBoundingClientRect().width,figures:[...node.querySelectorAll('svg')].map(svg=>svg.getBoundingClientRect().width)}));
 assert(mobile.figures.every(width=>width<=mobile.sectionWidth+1));assert(mobile.documentWidth<=mobile.viewport+1);
 await page.screenshot({path:out+'/preview-mobile.png'});assert.deepEqual(errors,[]);
 const receipt={checked_UTC:new Date().toISOString(),fulls:source.runs.length,metricsMatchSource:true,inlineSVG:2,temporalFoldWorks:true,mobile,errors,scope:'Local HTML rendering; no Paperclip access or publication'};
 await fs.writeFile(out+'/preview.json',JSON.stringify(receipt,null,2));console.log(JSON.stringify(receipt));
}finally{await browser.close();}
