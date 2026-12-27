from batch import *
def command(cwd,*args):
    subprocess.run([sys.executable,*args],cwd=cwd,check=True)
if __name__=='__main__':
    batch(['local'])
    for task in ('calibrate','evaluate','oracle'):command(root/'first','../'+task+'.py')
    batch(['run'])
    command(root/'first','../amplitude.py')
    batch(['controls','repeat_run','duplicate'])
    for s in ('fresh','fresh2'):launch((s,'local'))
    command(root,'validate.py','fresh','fresh2')
    for task in ('summarize','compare','report'):command(root,task+'.py')
    command(root,'-m','pytest','-q','check.py')
