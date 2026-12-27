from pathlib import Path
src=Path('../shared.py').read_text()
a=src.index("        if mode=='shared':")
b=src.index('        return answer',a)
src=src[:a]+'''        nonlocal cached
        if cached is None or cached[0]!=other.buffer.version:
            ids,inv=torch.unique(other.kk,return_inverse=True,sorted=True)
            q=reliability(other,other.o.covariance_px2,ids,inv)
            factor=peer_weights(other,q,ids,inv,mode)
            cached=(other.buffer.version,factor)
            use=(other.ii!=other.jj)&(other.jj==other.jj.max())&(other.raw>0).all(-1)&(other.membership>0)
            z=use.float()
            main.counts+=torch.stack([z.sum(),(z*q).sum(),(z*factor).sum(),(z*(factor<.5)).sum(),(z*(q<.85)).sum(),(z*(factor<1)).sum()]).double()
        other.membership=other.membership*cached[1]
'''+src[b:]
src=src.replace('    def select_other','    main.counts=torch.zeros(6,dtype=torch.float64,device=slam.poses_.device)\n    cached=None\n    def select_other')
src=src.replace("    assert mode in ('shared','sharedpixel')","    assert mode in PEER").replace("dict(secondary=st,steps=slam.second_solution.count)","dict(secondary=st,steps=slam.second_solution.count,counts=slam.joint_revision_model.counts.tolist())")
src=src.replace('class Integrator:',Path('peer.py').read_text()+'\nclass Integrator:')
Path('model.py').write_text(src)
