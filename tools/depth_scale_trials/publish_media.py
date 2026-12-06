"""Upload compact synchronized videos; full sources remain in result bundle."""
import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];A=ROOT/'results/depth-scale-trials-20261203/diagnosis-20261204'
sys.path.insert(0,str(ROOT/'tools/baseline_suite'))
from finish import SSH

def publish():
    options=['-o','ProxyCommand='+os.environ.get('VIO_BIBABOBA_PROXY_COMMAND','none')]
    files=[A/(c+'-all-drop-late-preview.mp4') for c in ('m3ed','terrasentia')]
    assert all(f.stat().st_size<10_000_000 for f in files)
    subprocess.run(['scp','-o','ConnectTimeout=15',*options,*map(str,files),'bibaboba-vm:/tmp/vio-suite-20261127/'],check=True,timeout=180)
    code=r'''from pathlib import Path
import sys,json,hashlib,uuid,urllib.request
r=Path(sys.argv[1]);exec((r/'publish.py').read_text().split('before=api')[0])
out={}
for name in FILES:
 content=(r/name).read_bytes();digest=hashlib.sha256(content).hexdigest()
 found=next((a for a in api('GET','/issues/'+ISSUE+'/attachments') if a.get('sha256')==digest),None)
 if found:result=found
 else:
  issue=api('GET','/issues/'+ISSUE);boundary='depthvideo_'+uuid.uuid4().hex
  data=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: video/mp4\r\n\r\n').encode()+content+f'\r\n--{boundary}--\r\n'.encode()
  result=api('POST','/companies/'+issue['companyId']+'/issues/'+ISSUE+'/attachments',raw=data,ctype='multipart/form-data; boundary='+boundary)
 request=urllib.request.Request(BASE+'/api/attachments/'+result['id']+'/content',headers={'Authorization':'Bearer '+token})
 with urllib.request.urlopen(request,timeout=90) as f:assert hashlib.sha256(f.read()).hexdigest()==digest
 case=name.split('-')[0]
 out[case]=dict(attachmentId=result['id'],filename=name,bytes=len(content),sha256=digest,roundtripVerified=True,url=BASE+'/api/attachments/'+result['id']+'/content',nativePlaybackVerified=False)
print(json.dumps(out))
'''.replace('FILES',repr([f.name for f in files]))
    raw=subprocess.check_output(SSH+options+['bibaboba-vm','python3 - /tmp/vio-suite-20261127'],input=code.encode(),timeout=240)
    result=json.loads(raw);(A/'video-published.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return result

if __name__=='__main__':publish()
