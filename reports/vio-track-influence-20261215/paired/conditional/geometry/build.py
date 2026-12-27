from pathlib import Path
import zipfile,json,sys
run=sys.argv[1]
jobs=json.loads(sys.argv[2])
src=Path('shared.py').read_text()
a=src.index('    def select_other')
b=src.index('    main.summary',a)
src=src[:a]+'''    main.select=select_main
    main.trace=[]
    attach_geometry(other,mode,reliability,main.trace)
'''+src[b:]
src=src.replace("('shared','sharedpixel')","('geometry','mass','sparse')").replace('steps=slam.second_solution.count)','steps=slam.second_solution.count,trace=slam.joint_revision_model.trace)')
src+='\n'+Path('geometry/info.py').read_text()
compile(src,'hook.py','exec')
with zipfile.ZipFile('d1.zip') as source,zipfile.ZipFile(run+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py'):
   z.writestr(k,source.read(k).replace(b'phase-right',b'geometry-right') if k.endswith('.py') else source.read(k))
 z.writestr('hook.py',src)
 z.writestr('jobs.json',json.dumps(jobs))
Path('launch_'+run+'.py').write_text(Path('launch_d1.py').read_text().replace("r/'d1'","r/'"+run+"'"))
