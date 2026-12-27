const {spawn}=require('node:child_process'),fs=require('node:fs');
const b=spawn(process.env.HOME+'/Library/Caches/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-mac-arm64/chrome-headless-shell',['--remote-debugging-pipe','--disable-background-networking','--disable-gpu','--user-data-dir='+process.cwd()+'/tmpcheck','about:blank'],{stdio:['ignore','ignore','ignore','pipe','pipe']});
let id=0,buf='',pending={};
function send(method,params={},sessionId){return new Promise((ok,no)=>{pending[++id]=[ok,no];b.stdio[3].write(JSON.stringify({id,method,params,sessionId})+'\0')})}
b.stdio[4].setEncoding('utf8');b.stdio[4].on('data',data=>{buf+=data;let a=buf.split('\0');buf=a.pop();for(let x of a){if(!x)continue;let r=JSON.parse(x);if(r.id){pending[r.id][r.error?1:0](r.error||r.result);delete pending[r.id]} }});
let end=setTimeout(()=>{b.kill();process.exit(2)},25000);
(async()=>{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true});
 const call=(cmd,p)=>send(cmd,p,sessionId);
 await call('Emulation.setDeviceMetricsOverride',{width:1150,height:1040,deviceScaleFactor:1,mobile:false});
 await call('Page.navigate',{url:'file://'+process.cwd()+'/smoke.html'});
 for(let i=0;i<60;i++){
  await new Promise(r=>setTimeout(r,150));let a=await call('Runtime.evaluate',{expression:"document.querySelector('#crosscheck')?.textContent"});
  if(a.result.value&&a.result.value!=='TESTING'){console.log(a.result.value);if(a.result.value.trim()!=='PASSED')throw Error(a.result.value);break}
  if(i===59)throw Error('timeout')
 }
 for(let i of [0,1,2,3]){
  await call('Runtime.evaluate',{expression:'change('+i+')'});
  await new Promise(r=>setTimeout(r,180));
  let a=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync('test-'+i+'.png',Buffer.from(a.data,'base64'));
 }
})().catch(err=>{console.log(err);process.exitCode=1}).finally(()=>{b.kill();clearTimeout(end)})
