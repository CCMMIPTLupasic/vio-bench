from summary import *
for tag in ('short','long','depth+','depth-','combined','white'):
    r=[a for a in read('stress') if a['kind']==tag]
    def field(k):return np.array([float(i[k]) for i in r])
    print(tag,len(r),np.round([np.median(field('scale'))*100,np.median(field('beta')),np.median(abs(field('scale')-field('expected')))*100,np.median(abs(field('beta')-field('px'))),field('valid').mean()*100],4))
