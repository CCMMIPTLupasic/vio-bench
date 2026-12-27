from pathlib import Path
src=Path('info.py').read_text()
a=src.index('    if mode not in')
b=src.index('        base=w[0',a)
mid=src[src.index('        J=A',a):b]
src=src[:a]+'''    if mode not in ('geometry','mass','sparse'):
        raise ValueError('Unknown protection rule')
    original=model.rows
    def rows(poses,patches,intrinsics,r,Ji,Jj,Jz,valid):
        ids,inv=torch.unique(model.kk,return_inverse=True,sorted=True)
        q=trust_fn(model,model.o.covariance_px2,ids,inv)
        hard=(q>=cutoff).to(q.dtype)
        head=model.jj.max()
        i=model.ii==head
        j=model.jj==head
        if mode=='sparse':
            active=j&(~i)&(model.membership>0)&(model.raw>0).all(-1)
            total,bad,frame=torch.stack([active.sum(),(active&(q<cutoff)).sum(),head]).tolist()
            if not should_check(total,bad):
                model.membership=model.membership*q
                trace.append((int(frame),None,None,1.))
                return original(poses,patches,intrinsics,r,Ji,Jj,Jz,valid)
        res,A,B,Z,w=original(poses,patches,intrinsics,r,Ji,Jj,Jz,valid)
'''+mid+src[b:]
src=src.replace("weak if mode=='geometry' else mass_ratio","mass_ratio if mode=='mass' else weak")
src+='''

def should_check(total, bad):
    """Check only if the removed share would reach at least one tenth."""
    return total > 0 and 10*bad >= total
'''
Path('info.py').write_text(src)
p=Path('build.py')
p.write_text(p.read_text().replace("('geometry','mass')","('geometry','mass','sparse')"))
