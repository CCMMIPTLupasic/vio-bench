from pathlib import Path
import zipfile,json,sys
def control(source,batch,jobs):
 with zipfile.ZipFile(source+'.zip') as src,zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for k in src.namelist():
   if k not in ('jobs.json','hook.py'):z.writestr(k,src.read(k))
  z.writestr('jobs.json',json.dumps(jobs))
  h=src.read('hook.py').decode()
  h=h.replace("elif style=='permute':","elif style=='permute' or style.startswith('singleShuffle'):").replace('rnd=((k*16807+unique[:,None])*48271)%2147483647','''if style.startswith('singleShuffle'):
            # Independent hash ordering by track and frame pair with four fixed seeds.
            seed=int(style[-1])+1
            r=(k+unique[:,None]*100+seed*73771)
            r=(r^(r>>16))*73244475
            r=(r^(r>>16))*73244475
            rnd=(r^(r>>16))%2147483647
            mean=torch.ones_like(mean)
        else:rnd=((k*16807+unique[:,None])*48271)%2147483647''').replace("if mode in ('singleDensity','singleNormalized','singleScalar'):","if mode in ('singleDensity','singleNormalized','singleScalar') or mode.startswith('singleShuffle'):")
  compile(h,'hook.py','exec')
  z.writestr('hook.py',h)
 Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
if __name__=='__main__':control('n6',sys.argv[1],json.loads(sys.argv[2]))
