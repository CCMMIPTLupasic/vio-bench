from models import *
def one(rows,**filters):
    a=[r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
    assert len(a)==1,filters
    return a[0]
def build():
    result=[]
    for n in routes:
        for mode in ['main','wide']:
            plain=read(n+'-'+mode+'-ape.csv')
            gains=read(n+'-'+mode+'-gain.csv')
            ref=one(plain,model='checked')
            for tag in ['control','forced','direct','residual','transfer']:
                if tag=='transfer' and n in ('m3ed','rosario'):continue
                row=dict(ds=n,points=100 if mode=='main' else 121,experiment=tag,checked=ref['ape'])
                for model in models[1:]:
                    if tag in ('control','forced'):
                        r=one(gains,gate=int(tag=='control'),model=model)
                    elif tag=='transfer':
                        r=one(read(n+'-transfer.csv'),mode=mode,model=model)
                    else:r=one(plain,mode='raw' if tag=='direct' else 'after_bias',model=model)
                    assert (r['poses'],r['paired']) == (ref['poses'],ref['paired'])
                    row[model]=r['ape']
                result.append(row)
    write('summary.csv',result)
if __name__=='__main__':build()
