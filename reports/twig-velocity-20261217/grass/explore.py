from gallery import files,frames,idx,runs
import numpy as np,io,os,zipfile,sys,json,base64
from pathlib import Path
if 'DAY' in os.environ:sys.path.insert(0,str(Path(os.environ["DAY"])/"support"))
sys.path.append('..')
from analyze_run import pairs,align
new=zipfile.ZipFile('../gpu/'+('continuity-results.zip' if Path('../gpu/continuity-results.zip').is_file() else 'seven.zip'))
def trip(k):
    ds='Grass0'+str(k)
    n='grass'+str(k)
    src='extra/'+n+'/'+n
    z=np.load(io.BytesIO(runs.read(src+'.npz')))
    t=z['times_ns']/1e9;g=z['gt']
    assert np.all(z['lever']==0)
    line=[];ape=[]
    for a,m in ((runs,'turn-check'),(new,'continuity')):
        key=src+'-single'+m+'/'
        p=np.loadtxt(io.BytesIO(a.read(key+'live.txt')))
        j,i=pairs(p[:,0],g)
        if not line:
            line=[g[i,0]-t[0],*g[i,1:3].T]
        np.testing.assert_array_equal(line[0],g[i,0]-t[0])
        x=align(p[j,1:4],g[i,1:4])
        e=np.linalg.norm(x-g[i,1:4],axis=1)
        line.extend([*x[:,:2].T,e]);ape.append(float(np.sqrt(np.mean(e**2))))
        np.testing.assert_allclose(ape[-1],json.loads(a.read(key+'result.json'))['record']['APE'],atol=1.e-7)
    shots=[]
    detail=zipfile.ZipFile("detail.zip")
    for f in sorted(files(ds)+[s for s in detail.namelist() if s.startswith(ds+"/")],key=idx):
        q=idx(f);assert int(Path(f).stem.split('-')[1])==z['times_ns'][q]
        dt=t[q]-t[0];b=int(np.argmin(abs(line[0]-dt)))
        assert abs(line[0][b]-dt)<.11
        shots.append([q,round(dt,3),b,base64.b64encode((frames if f in frames.namelist() else detail).read(f)).decode()])
    print(ds,len(shots),ape)
    return dict(name=ds,rows=np.stack(line,axis=1).round(4).tolist(),ape=ape,photos=shots,count=len(t),sec=round(t[-1]-t[0]))
Path('Grass01-Grass02.html').write_text(Path('explore.tpl').read_text().replace('##DATA##',json.dumps([trip(1),trip(2)],separators=(',',':'))))
