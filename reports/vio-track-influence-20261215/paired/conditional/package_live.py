from pathlib import Path
import zipfile,sys,json
run=sys.argv[1]
jobs=json.loads(sys.argv[2])
with zipfile.ZipFile('c1.zip') as source,zipfile.ZipFile(run+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py','pose_pass.py'):z.writestr(k,source.read(k))
 z.writestr('jobs.json',json.dumps(jobs))
 text=Path('hook.py').read_text()
 text=text[:text.index('def install(mode):')]+'''
def install(mode):
    from pose_pass import HeadCorrection
    assert mode in ('bounded','boundedunit','boundedpixel')
    option={'bounded':'pooled-schur','boundedunit':'unit-schur','boundedpixel':'pixel-schur'}[mode]
'''+text[text.index('    from tools.native_joint import sparse_frontend,live_packets'):]
 text=text.replace("    assert mode=='diagnostic' or mode in [a+'-'+b for a in ('unit','pixel','pooled') for b in ('fixed','schur')]","")
 text=text.replace('    scope=type(model).rows.__globals__','').replace("    student=scope['student_t_torch']",'')
 text=text.replace('            self.offsets={}', '            self.adjust=HeadCorrection()')
 text=text[:text.index('                first,updates=')]+'''                first,shift=self.conditional_pending.pop(available)
                assert first+len(rows)==available+1 and consumer.anchor is not None
                rows=np.array(rows,copy=True)
                rows[:,1:4]+=consumer.anchor.rotation.apply(shift)
'''+text[text.index('                self.published+='):]
 text=text[:text.index('            if k%2==0:')]+'''            if k%2==0:
                with torch.no_grad():
                    delta=linearize(slam,SE3,option)[option]
                self.windows.append(len(delta))
                self.counter+=1
                shift=self.adjust.step(delta,k+1,first,k,slam.S_slam-slam.kf_stride)
            else:
                shift=np.zeros((1,3))
                self.repeat_tail=True
            self.conditional_pending[k]=(first,shift)
'''+text[text.index('        stats=advance('):]
 text=text.replace("                rows[:,1:4]+=consumer.anchor.rotation.apply(shift)","""                if len(rows)==1 and getattr(self,'last_position_shift',None) is not None and available%2:
                    world=self.last_position_shift[None]
                else:
                    world=consumer.anchor.rotation.apply(shift)
                self.last_position_shift=world[-1].copy()
                rows[:,1:4]+=world""")
 text=text[:text.index("            if mode=='diagnostic':",text.index('        if last:'))]+text[text.index('        return stats'):]
 text=text.replace('            self.samples=[]','').replace('                self.repeat_tail=True','')
 Path('live_hook.py').write_text(text)
 code=Path('pose_pass.py').read_text()+'\n'+Path('bounded.py').read_text()
 for name,s in [('hook.py',text),('pose_pass.py',code)]:
  compile(s,name,'exec')
  z.writestr(name,s)
Path('launch_'+run+'.py').write_text(Path('launch_c1.py').read_text().replace("r/'c1'","r/'"+run+"'"))
