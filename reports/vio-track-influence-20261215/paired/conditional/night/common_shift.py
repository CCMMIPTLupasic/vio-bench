"""One conditional update of a regularized common subpixel offset in each group."""
import torch

FIELD=('field','fieldgate','fieldperm','individual','individualgate','fieldsolo','fieldscalar','fieldsmall','fieldlarge')

def offsets(M,residual,weights,keys,variance):
    """Minimize sum_i w_i ||r_i - M_i[:,:2] u_g||² + sum_g ||u_g||² / variance."""
    labels,idx=torch.unique(keys,sorted=True,return_inverse=True)
    A=M[:,:,:2]
    h=A.transpose(1,2)@A
    g=(A.transpose(1,2)@residual[:,:,None])[:,:,0]
    row=torch.stack([h[:,0,0],h[:,0,1],h[:,1,1],g[:,0],g[:,1]],1)
    totals=row.new_zeros((len(labels),5))
    totals.index_add_(0,idx,row*weights[:,None])
    a,b,c,x,y=totals.unbind(1)
    a=a+1/variance
    c=c+1/variance
    det=(a*c-b.square()).clamp_min(1/variance**2)
    return torch.stack([(c*x-b*y)/det,(a*y-b*x)/det],1)[idx]

def randomize_cells(cell,pair,active,kk):
    """Permute labels among active rows within the same pair; preserve label cardinalities."""
    index=pair*2+active.long()
    old=index.argsort(stable=True)
    key=(kk.long()*1103515245+pair*12345)%2147483647
    p=key.argsort(stable=True)
    new=p[index[p].argsort(stable=True)]
    copy=cell.clone()
    copy[old]=cell[new]
    return copy

def attach_shift(model,mode):
    rows=model.rows
    def adjusted(poses,patches,intrinsics,r,Ji,Jj,Jz,valid):
        res,A,B,Z,w=rows(poses,patches,intrinsics,r,Ji,Jj,Jz,valid)
        enabled=(model.ii!=model.jj)&model.pixel_support&(model.membership>0)
        pair=model.ii.long()*model.slam.N+model.jj.long()
        if mode.startswith('individual'):
            keys=torch.arange(len(pair),device=pair.device)
        else:
            mid=patches.shape[-1]//2
            pos=patches[0,model.kk,:2,mid,mid]
            width={'fieldsmall':40,'fieldlarge':120}.get(mode,80)
            xy=(pos/width).floor().long().clamp(0,255)
            cell=xy[:,0]+256*xy[:,1]
            if mode=='fieldperm':cell=randomize_cells(cell,pair,enabled,model.kk)
            keys=pair*(256**2)+cell
        residual=res[0,:,:,0]
        if mode=='fieldscalar':
            # Group-size-only control without shared signed residuals.
            ids,idx=torch.unique(keys,return_inverse=True)
            n=w.new_zeros(len(ids))
            n.index_add_(0,idx,enabled.to(w.dtype))
            factor=torch.where(enabled,2./(1.+n[idx]),1.)
            model.membership=model.membership*factor
            w=w*factor[None,:,None,None]
        else:
            D=model.M[:,:,:2]
            u=offsets(model.M,residual,w[0,:,0,0]*enabled,keys,2.)
            u=u*enabled[:,None]
            model.targets=model.targets-u[None]
            residual=residual-(D@u[:,:,None])[:,:,0]
            res=residual[None,:,:,None]
            s=residual.square().sum(-1)
            robust=(model.nu+model.dims)/(model.nu+s)
            w=(robust*model.membership)[None,:,None,None].expand_as(w)
        s=residual.square().sum(-1)
        cost=.5*(model.nu+model.dims)*torch.log1p(s/model.nu)
        # Ridge is constant for all candidate pose/depth steps within this line search.
        model.data_cost=float((cost*model.membership).double().sum())
        return res,A,B,Z,w
    model.rows=adjusted
