from run import *
if __name__=='__main__':
    rows=[]
    for line in Path('clips.txt').read_text().split():
        n=line.split(':')[0]
        rows+=one(n)+one(n,stereo=True)+one(n,stereo='duplicate')
        save('fresh',rows)
