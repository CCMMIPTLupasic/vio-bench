from common import *
def compare(src,metric='ape',base='current',limit=10,extra=(),v=None):
 r=read(src)
 if v:r=[q for q in r if q['variant']==v]
 cols=list(dict.fromkeys((q['variant'],q['ds']) for q in r))
 values={}
 for q in r:
    values.setdefault(q['model'],{})[(q['variant'],q['ds'])]=float(q[metric])
 values={k:np.array([a[t] for t in cols]) for k,a in values.items() if len(a)==len(cols)}
 ref=values[base];print('order:',cols[:6])
 def cost(k):
    x=values[k]/ref-1
    return np.mean(x)+.4*max(0,np.max(x))
 for k in dict.fromkeys([base,*extra]+sorted(values,key=cost)[:limit]):
    x=values[k]/ref-1
    print(k,'%.2f%% (worst %+.2f%%)'%(100*x.mean(),100*x.max()),' '.join('%.4f'%m for m in values[k]))
if __name__=='__main__':
 import sys
 compare(*sys.argv[1:])
