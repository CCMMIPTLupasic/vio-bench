"""Generate isolated B0/V1/V2 packages, preserving the original snapshot."""
from pathlib import Path
import os,json,hashlib,zipfile,sys
root=Path(__file__).resolve().parent
src=root.parent/'twig-velocity-20261217'/'observer'
lock=json.loads((src/'observer.lock.json').read_text())
target='tools/native_joint/revision_model.py'
def version(tag):
    assert tag in ['B0','V1','V2']
    code=(src/target).read_text()
    if tag=='B0':return code
    i=code.index('class RevisionModel:')
    code=code[:i]+"""
def _ablate_pixel(C):
    if TAG == 'V1':
        return torch.eye(2, dtype=C.dtype, device=C.device).expand_as(C)
    return C

def _ablate_geometry(C, gradient, extra):
    if TAG == 'V2':
        variance = torch.einsum('ni,nij,nj->n', gradient, C, gradient)
        return torch.zeros_like(gradient), extra + variance.clamp_min(0)
    return gradient, extra

""".replace('TAG',repr(tag))+code[i:]
    def sub(a,b):
        nonlocal code
        assert code.count(a)==1,a
        code=code.replace(a,b)
    sub('self.o = o','from dataclasses import replace\n        self.o = replace(o, covariance_px2=_ablate_pixel(o.covariance_px2))')
    sub('self.gradient = make(g)\n        self.extra = make(extra)','self.gradient, self.extra = _ablate_geometry(self.o.covariance_px2, make(g), make(extra))')
    sub('student_df=self.nu,',f'student_df=self.nu, ablation="{tag}",')
    compile(code,target,'exec')
    return code
def build():
    for tag in ['B0','V1','V2']:
        with zipfile.ZipFile(root/(tag+'-visual.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for name,digest in lock['files'].items():
                body=(src/name).read_bytes()
                assert hashlib.sha256(body).hexdigest()==digest
                z.writestr(name,version(tag).encode() if name==target else body)
def test():
    sys.path.insert(0,str(src))
    import torch
    from tools.native_joint.uncertainty_torch import conditional_whitener_torch as white
    torch.manual_seed(19)
    for tag in ('V1','V2'):
        ns={'__name__':'tools.native_joint.revision_model','__package__':'tools.native_joint'}
        exec(version(tag),ns)
        for dt in [torch.float32,torch.float64]:
            C=torch.randn(512,2,2,dtype=dt)
            eye=torch.eye(2,dtype=dt).expand_as(C)
            C0=C@C.transpose(1,2)+eye
            g=torch.randn(512,2,dtype=dt)
            extra=torch.rand(512,dtype=dt)
            p=torch.rand(512,dtype=dt)+.1
            p[::7]=0
            active=p>0
            B=ns['_ablate_pixel'](C0)
            torch.testing.assert_close(B,eye if tag=='V1' else C0)
            gradient,d=ns['_ablate_geometry'](B,g,extra)
            W=white(B,gradient,p,d)
            assert torch.all(W[~active,2]==0)
            M=W[active].double()
            cov=torch.linalg.inv(M.transpose(1,2)@M)
            cg=(B@g[:,:,None])[:,:,0]
            rho=1/p[active]+extra[active]+(cg*g).sum(1)[active]
            torch.testing.assert_close(cov[:,2,2],rho.double(),rtol=2e-6,atol=1e-6)
            torch.testing.assert_close(cov[:,:2,2],(cg[active] if tag=='V1' else torch.zeros_like(cg[active])).double(),rtol=2e-6,atol=1e-6)
        print(tag,'measurement checks OK')
if __name__=='__main__':build();test()
