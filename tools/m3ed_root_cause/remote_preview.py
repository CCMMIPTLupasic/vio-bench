"""Read-only browser QA in an isolated Firefox profile on the report host."""
import json,time
from pathlib import Path
import paramiko
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/m3ed-root-cause-20261206'

REMOTE=r'''
from pathlib import Path
import json,threading,subprocess,os,signal,time,urllib.parse
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
root=Path('/home/bibaboba/projects/vio-bench');out=root/'results/m3ed-root-cause-20261206';source=(root/'results/baseline-suite-20261127/.rootcause-qa.html').read_text();allresults=[]
for width,height,mode in [(1440,1100,'desktop'),(390,844,'mobile')]:
 event=threading.Event();result={}
 expected=json.loads((out/'analysis.json').read_text())['all_CT3_motion']['along_GT_ratio_on_original_pairs']['median']
 js=r"""<script>(async()=>{const result={width:WIDTH,metricsMatchSource:false};const fail=m=>{throw Error(m)};const wait=async(f,ms=12000)=>{const end=performance.now()+ms;while(!f()){if(performance.now()>end)fail('timeout');await new Promise(r=>setTimeout(r,40));}};try{const root=document.getElementById('m3ed-rootcause-20261206'),v=document.getElementById('m3edRootVideo'),slider=document.getElementById('m3edRootSeek'),canvas=document.getElementById('m3edRootOverlay'),timeline=document.getElementById('m3edRootTimeline');if(!root.textContent.includes(EXPECTED.toFixed(4)))fail('metric mismatch');result.metricsMatchSource=true;root.querySelector('.m3ed-root-grid').scrollIntoView();v.muted=true;await v.play();await wait(()=>v.videoWidth>0&&v.videoHeight>0);v.pause();await wait(()=>v.readyState>=1);slider.value='20.4';slider.dispatchEvent(new Event('input',{bubbles:true}));await wait(()=>!v.seeking&&v.readyState>=2);if(!document.getElementById('m3edRootLabel').textContent.includes('Кадр 170'))fail('frame170');result.seekToFrame170=true;if(!canvas.getContext('2d').getImageData(0,0,640,400).data.some((x,i)=>i%4===3&&x>0))fail('overlay');result.overlayVisible=true;const original=timeline.getAttribute('viewBox'),x=70+115.2/123.12*760,screen=new DOMPoint(x,100).matrixTransform(timeline.getScreenCTM());timeline.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:screen.x,clientY:screen.y}));await wait(()=>!v.seeking);const caption=document.getElementById('m3edRootLabel').textContent;result.chartSeekFrame=Number(/Кадр (\d+)/.exec(caption)[1]);if(Math.abs(result.chartSeekFrame-960)>3)fail('chart frame '+result.chartSeekFrame);result.chartSeekNearFrame960=true;result.viewPreserved=original===timeline.getAttribute('viewBox');result.videoDimensions=[v.videoWidth,v.videoHeight];result.videoCurrentSrc=v.currentSrc;result.videoError=v.error?v.error.code:null;result.videoDecoded=v.videoWidth>0&&v.videoHeight>0;if(!result.videoDecoded)fail('video not decoded '+result.videoDimensions);result.actualWidth=innerWidth;result.scrollWidth=document.documentElement.scrollWidth;if(WIDTH===390&&result.scrollWidth>innerWidth+1)fail('mobile overflow');result.errors=window.__rootQAErrors||[];if(result.errors.length)fail('pageerror');result.status='passed';document.querySelectorAll('body>*').forEach(n=>{if(n!==root)n.style.display='none'});document.body.style.cssText='height:HEIGHTpx;overflow:hidden;margin:0;padding:0';document.documentElement.style.overflow='hidden';root.style.cssText='display:block;height:HEIGHTpx;overflow:auto';root.scrollTop=root.querySelector('.m3ed-root-grid').offsetTop-root.offsetTop;}catch(e){result.status='failed';result.error=String(e)}finally{await fetch('/qa',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(result)});}})();</script><img src="/hold.svg" style="display:none" loading="eager">""".replace('WIDTH',str(width)).replace('HEIGHT',str(height)).replace('EXPECTED',repr(expected))
 page=source.replace('<meta charset','<script>window.__rootQAErrors=[];addEventListener("error",e=>window.__rootQAErrors.push(e.message));</script><meta charset',1).replace('</html>',js+'</html>')
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*a):pass
  def do_POST(self):
   nonlocal_dummy=None
   if self.path=='/qa':result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))));event.set();self.send_response(200);self.end_headers();self.wfile.write(b'ok')
  def do_GET(self):
   if self.path=='/hold.svg':
    event.wait(35);body=b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>';self.send_response(200);self.send_header('Content-Type','image/svg+xml');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
   if self.path=='/results/baseline-suite-20261127/.rootcause-qa.html':
    body=page.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
   file=(root/urllib.parse.unquote(self.path).lstrip('/')).resolve()
   if not str(file).startswith(str(root/'results')+'/') or not file.is_file():self.send_response(404);self.end_headers();return
   total=file.stat().st_size;start=0;end=total-1;rang=self.headers.get('Range')
   if rang:
    a,b=rang.removeprefix('bytes=').split('-',1);start=int(a);end=min(int(b),end) if b else end;self.send_response(206);self.send_header('Content-Range',f'bytes {start}-{end}/{total}')
   else:self.send_response(200)
   self.send_header('Content-Type','video/mp4' if file.suffix=='.mp4' else 'application/octet-stream');self.send_header('Content-Length',str(end-start+1));self.send_header('Accept-Ranges','bytes');self.end_headers()
   try:
    with file.open('rb') as f:
     f.seek(start);remaining=end-start+1
     while remaining:
      body=f.read(min(65536,remaining))
      if not body:break
      self.wfile.write(body);remaining-=len(body)
   except (BrokenPipeError,ConnectionResetError):pass
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start();port=server.server_address[1]
 profile=Path.home()/'snap/firefox/common'/('vio-rootcause-'+mode);profile.mkdir(parents=True,exist_ok=True);screenshot=out/('preview-'+mode+'.png')
 env=dict(os.environ,MOZ_WEBRENDER='0',LIBGL_ALWAYS_SOFTWARE='1');cmd=['/snap/bin/firefox','--headless','--no-remote','--profile',str(profile),'--window-size',f'{width},{height}','--screenshot',str(screenshot),f'http://127.0.0.1:{port}/results/baseline-suite-20261127/.rootcause-qa.html']
 process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,start_new_session=True)
 try:stdout,stderr=process.communicate(timeout=45)
 except subprocess.TimeoutExpired:
  os.killpg(process.pid,signal.SIGTERM);stdout,stderr=process.communicate(timeout=5);result.update(status='timeout')
 server.shutdown();server.server_close();result.update(mode=mode,exit=process.returncode,screenshot=screenshot.exists(),stderr_tail=stderr.decode(errors='replace')[-250:]);allresults.append(result)
print(json.dumps({'checks':allresults,'scope':'IsolatedFirefox onbibaboba,temporaryHTTPQA,notmethodexperiment'}))
'''


def main():
 c=paramiko.SSHClient();c.load_host_keys('/Users/higz/.ssh/known_hosts');c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('10.254.78.30',username='bibaboba',key_filename='/Users/higz/.ssh/id_ed25519',timeout=8,auth_timeout=8,allow_agent=True,look_for_keys=False)
 remote='/home/bibaboba/projects/vio-bench';s=c.open_sftp()
 def mkdir(path):
  try:s.stat(path)
  except FileNotFoundError:s.mkdir(path)
 mkdir(remote+'/results/m3ed-root-cause-20261206')
 for src,dst in [(ROOT/'results/baseline-suite-20261127/report.html',remote+'/results/baseline-suite-20261127/.rootcause-qa.html'),(OUT/'analysis.json',remote+'/results/m3ed-root-cause-20261206/analysis.json'),(OUT/'ride-h264.mp4',remote+'/results/m3ed-root-cause-20261206/ride-h264.mp4')]:
  try:identical=s.stat(dst).st_size==src.stat().st_size
  except FileNotFoundError:identical=False
  if not identical:s.put(str(src),dst)
 i,o,e=c.exec_command('python3 -',timeout=110);i.write(REMOTE);i.channel.shutdown_write();body=o.read().decode();error=e.read().decode();code=o.channel.recv_exit_status();(OUT/'remote-preview.log').write_text(body+'\n'+error);assert code==0,(code,error)
 result=json.loads(body);result['checked_unix']=time.time();(OUT/'preview.json').write_text(json.dumps(result,indent=2))
 for item in result['checks']:
  if item.get('screenshot'):s.get(remote+'/results/m3ed-root-cause-20261206/preview-'+item['mode']+'.png',str(OUT/('preview-'+item['mode']+'.png')))
 s.close();c.close();print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
