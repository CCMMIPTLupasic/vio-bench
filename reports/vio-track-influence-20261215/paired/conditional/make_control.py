import zipfile,json
from pathlib import Path
src=Path('hook.py').read_text()
a=src.index('    dual=')
b=src.index('    R=SE3',a)
src=src[:a]+'''
    def factors(C):
        branch.o=dataclasses.replace(model.o,covariance_px2=C)
        branch.data_version=-1
        return branch.rows(poses,patches,K,r,*jac,v)
    def add(key,rows,weights):
        weighted=(*rows[:-1],rows[-1]*weights[None,:,None,None])
        h=normal_blocks(weighted,model.ii-fixed,model.jj-fixed,inv,n-fixed,len(ids),birth,model.birth_prior-d,True)
        matrices[key]=h["schur"]
    own=factors(cov)
    add("own",own,trust)
    for seed,C,joint,scalar in controls(model,ids,inv,n,cov,trust):
        add("scalar"+str(seed),own,scalar)
        add("joint"+str(seed),factors(C),joint)
'''+src[b:]
src+=Path('placebo.py').read_text()
src=src.replace('diagnostic','placebo')
compile(src,'hook.py','exec')
with zipfile.ZipFile('c1.zip') as source,zipfile.ZipFile('c5.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py','runner.py'):z.writestr(k,source.read(k))
 z.writestr('jobs.json',json.dumps([['m3ed','placebo'],['winter','placebo']]))
 z.writestr('hook.py',src)
 z.writestr('runner.py',source.read('runner.py').replace(b'diagnostic',b'placebo'))
Path('launch_c5.py').write_text(Path('launch_c1.py').read_text().replace("r/'c1'","r/'c5'"))
