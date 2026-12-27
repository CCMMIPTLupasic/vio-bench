from pathlib import Path
import hashlib,zipfile,json,os
root=Path(__file__).parent
files=list(json.loads((root/'observer.lock.json').read_text())['files'])
files+=['README.md','TWIG-VIO-Observer.pdf','observer.lock.json','tree_frames.zip','tree_packet.npz','walkthrough.py','results.csv','latency.csv','teach.py','Tree-Tunnel.html','point_lesson.py','lesson.tpl']
dest=root.parent/'TWIG-VIO-Observer.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(root/f,f)
    z.writestr('MANIFEST.sha256',''.join(hashlib.sha256((root/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
print(dest.stat().st_size)
