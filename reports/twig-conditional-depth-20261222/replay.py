from batch import *
def command(cwd,*args):
    subprocess.run([sys.executable,*args],cwd=cwd,check=True)
if __name__=='__main__':
    batch(['local'])
    for c in ['conditional','signed']:command(root/'first','../'+c+'.py')
    batch(['run','shifts'])
    for c in ['summarize','diagnose','report']:command(root,c+'.py')
    command(root,'-m','pytest','-q','check.py')
