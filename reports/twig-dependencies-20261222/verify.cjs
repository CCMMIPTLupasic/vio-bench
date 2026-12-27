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
 await call('Page.navigate',{url:'file://'+process.cwd()+'/TWIG-clouds.html'});
 await new Promise(r=>setTimeout(r,500));
 const a=await call('Runtime.evaluate',{expression:`(()=>{
 let count=0;for(let n of Object.keys(M.data)){R.value=n;route();for(let key of Object.keys(M.data[n])){K.value=key;for(let v of ['abs','signed']){V.value=v;for(let t of ['width','quantile']){S.value=t;draw();if(!loc.length||E('stats').textContent.includes('NaN'))throw Error(key);count++}}}}
 R.value='m3ed';route();K.value='v10';V.value='abs';S.value='width';draw();return count})()`});
 if(a.exceptionDetails)throw Error(JSON.stringify(a.exceptionDetails));
 console.log(a.result.value);
 if(a.result.value!==368)throw Error("count");
 let z=await call('Page.captureScreenshot',{format:'png'});fs.writeFileSync('Tree-Tunnel.png',Buffer.from(z.data,'base64'));
})().catch(err=>{console.log(err);process.exitCode=1}).finally(()=>{b.kill();clearTimeout(end)})
