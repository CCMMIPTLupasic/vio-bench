from run import *
if __name__=='__main__':
    rows=[]
    for n in names:
        rows+=one(n,stereo='duplicate');save('duplicate',rows)
