from nav import *
def controls(a,mask,ix):
    w=scores(a)['aff_max'][mask]
    aff=1/(1+(w/2)**2)
    cross=transverse(a)
    out={}
    for method,v in [('aff_max',aff),('cross',1/(1+(np.nan_to_num(cross[mask])/2)**2)),('cross_max',1/(1+(np.maximum(np.nan_to_num(cross),past(a,cross))[mask]/2)**2))]:
        out[method]=v
        mean=(np.bincount(ix,weights=v)/np.bincount(ix))[ix]
        out[method+'_edge']=mean
        out[method+'_norm']=v/mean
    return out
if __name__=='__main__':
    rows=[]
    for w in [30,9]:
        for n in names:
            rows+=nav(n,w,controls);save('controls',rows)
