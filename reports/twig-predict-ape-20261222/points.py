import numpy as np
def balanced_points(points,count,width,height,border=20):
    """Round-robin among occupied cells; empty cells never require a query.

    Fixed backend slots are padded only as explicitly invalid slots. The tracker
    does not receive these dummy queries; their BA weights remain zero.
    """
    points=np.asarray(points,dtype=np.float32).reshape(-1,3)
    keep=np.isfinite(points).all(1)&(points[:,0]>=border)&(points[:,0]<width-border)&(points[:,1]>=border)&(points[:,1]<height-border)
    points=points[keep]
    # Stable tie-breaking makes extraction independent of Python hash ordering.
    order=np.argsort(-points[:,2],kind='stable');points=points[order]
    g=int(round(np.sqrt(count)));buckets={}
    for k,(x,y,score) in enumerate(points):
        cell=(min(int(x*g/width),g-1),min(int(y*g/height),g-1))
        buckets.setdefault(cell,[]).append(k)
    picked=[];level=0
    while len(picked)<count:
        eligible=[ids[level] for ids in buckets.values() if len(ids)>level]
        if not eligible:break
        eligible.sort(key=lambda i:(-float(points[i,2]),i))
        picked.extend(eligible[:count-len(picked)]);level+=1
    n=len(picked);xy=np.tile([width/2,height/2],(count,1)).astype(np.float32)
    valid=np.zeros(count,dtype=bool);scores=np.zeros(count,dtype=np.float32)
    if n:xy[:n]=points[picked,:2];scores[:n]=points[picked,2];valid[:n]=True
    return xy,valid,scores
