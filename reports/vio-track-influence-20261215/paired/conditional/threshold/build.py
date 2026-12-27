from pathlib import Path
import zipfile,json
src=Path('dual_controls.py').read_text()
src=src.replace("    other=copy.copy(main)","    main.counts=torch.zeros(6,dtype=torch.float64,device=slam.poses_.device)\n    other=copy.copy(main)")
src=src.replace("if mode.startswith('sharedperm'):","if mode.startswith('permu'):").replace("trust,int(mode[-1]))","trust,0)")
src=src.replace("            other.membership=other.membership*trust","""            factor=strength(trust,mode)
            accumulate(main,other,trust,factor)
            other.membership=other.membership*factor""")
src=src.replace("assert mode in ('shared','sharedpixel','sharedperm0','sharedperm1')","assert mode.startswith(('power','permu','gate'))")
src=src.replace("dict(secondary=st,steps=slam.second_solution.count)","dict(secondary=st,steps=slam.second_solution.count,counts=slam.joint_revision_model.counts.tolist())")
src+='\n'+Path('threshold/strength.py').read_text()
Path('threshold/model.py').write_text(src)
jobs=[['m3ed',m] for m in ['power2','power4','power8','power16','power32','power64','gate90','gate95','gate99','permu4','permu16']]+[['rosario',m] for m in ['power4','power16','gate95']]
with zipfile.ZipFile('d3.zip') as source,zipfile.ZipFile('e1.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py'):z.writestr(k,source.read(k))
 z.writestr('jobs.json',json.dumps(jobs))
 compile(src,'hook.py','exec')
 z.writestr('hook.py',src)
Path('launch_e1.py').write_text(Path('launch_d3.py').read_text().replace("r/'d3'","r/'e1'"))
for k,new in [('progress.py','strength_progress.py'),('fetch_results.py','strength_fetch.py')]:
 s=Path(k).read_text().replace('[cd]*','e[0-9]*')
 if k=='progress.py':
  s=s[:s.index('for ds in')]+s[s.index('for d in sorted'):s.index("print((s/'prefetch.log'")]
 Path(new).write_text(s)
