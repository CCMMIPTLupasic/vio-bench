"""Generate a standalone interactive inspector of the recorded KLT correspondences."""
from walkthrough import *
import zipfile,base64
a,keep,ratio,px,epi,seed=sample()
source=[]
for k,(i,j,x,y,u,v,rho) in enumerate(a['rows']):
    reasons=[]
    if not .3<ratio[k]<3:reasons.append('коэффициент вне диапазона (0,3 · 3)')
    if not epi[k]<1.2:reasons.append('поперечная ошибка ≥ 1,2 пикселя')
    if not px[k]>10:reasons.append('параллакс ≤ 10 пикселей')
    first=not reasons
    if first and not keep[k]:
        assert px[k]<20
        reasons.append('параллакс меньше уточнённого порога 20 пикселей')
    assert (not reasons)==bool(keep[k])
    source.append(dict(id=k,i=int(i),j=int(j),x=x,y=y,u=u,v=v,z=1/rho,ratio=ratio[k],par=px[k],epi=epi[k],keep=bool(keep[k]),first=first,why=reasons))
with zipfile.ZipFile(root/'tree_frames.zip') as z:
    imgs=[base64.b64encode(z.read(k)).decode() for k in sorted(z.namelist())]
tpl=(root/'lesson.tpl').read_text()
(root/'Tree-Tunnel.html').write_text(tpl.replace('@@ROWS@@',json.dumps(source,allow_nan=False)).replace('@@IMGS@@',json.dumps(imgs)))
