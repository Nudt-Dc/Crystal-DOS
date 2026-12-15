"""MP probe mathematics and synthetic checks."""
import numpy as np
from scipy.integrate import trapezoid
D=['D1','D2','D3','D4','D5']
ALPHAS=10.**np.arange(-4,4)
def descriptors(e,y):
    assert (np.diff(e)>0).all() and e[0]==-10 and e[-1]==8
    v=trapezoid(y,e,axis=1)
    ok=np.isfinite(y).all(1)&(y.min(1)>=0)&(v>0)&np.isfinite(v)
    y=np.divide(y,v[:,None],out=np.zeros_like(y),where=ok[:,None])
    def interp(a):
        j=np.searchsorted(e,a)
        if e[j]==a:return y[:,j]
        return y[:,j-1]+(y[:,j]-y[:,j-1])*(a-e[j-1])/(e[j]-e[j-1])
    def region(a,b):
        idx=(e>a)&(e<b)
        w=np.r_[a,e[idx],b]
        spec=np.column_stack((interp(a),y[:,idx],interp(b)))
        return w,spec,trapezoid(spec,w,axis=1)
    _,_,d1=region(-.5,.5)
    lo,l,d5=region(-10,0)
    hi,h,u=region(0,8)
    ok&=(d5>0)&(u>0)
    with np.errstate(invalid='ignore',divide='ignore'):
        d2=trapezoid(l*lo,lo,axis=1)/d5
        d3=trapezoid(h*hi,hi,axis=1)/u
        d4=np.sqrt(trapezoid(l*(lo-d2[:,None])**2,lo,axis=1)/d5)
    z=np.column_stack((d1,d2,d3,d4,d5))
    ok&=np.isfinite(z).all(1)
    return z,ok
def standard(x,i):
    sd=x[i].std(0,ddof=1)
    return (x-x[i].mean(0))/np.where(sd>1e-12,sd,1.)
def ridge(x,y,idx):
    i,v,t=idx
    x=standard(x,i)
    mu=y[i].mean(0)
    ev,U=np.linalg.eigh(x[i].T@x[i])
    W=U.T@(x[i].T@(y[i]-mu))
    coef=U@(W[None,:,:]/(ev[None,:,None]+ALPHAS[:,None,None]))
    val=np.abs(x[v]@coef+mu-y[v]).mean(1)
    choice=val.argmin(0)
    pred=x[t]@coef[choice,:,np.arange(5)].T+mu
    assert np.isfinite(pred).all()
    return pred,ALPHAS[choice]
def agreement(z,p,perm):
    def pair(a,b):
        cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        return cos,((a-b)**2).mean(1)
    return np.column_stack((*pair(z,p),*pair(z[perm],p)))
def check():
    x=np.linspace(-10,8,576)
    vals,ok=descriptors(x,np.array([np.ones_like(x),np.zeros_like(x)]))
    assert ok.tolist()==[True,False]
    np.testing.assert_allclose(vals[0],[1/18,-5,4,np.sqrt(100/12),10/18],atol=4e-5)
    rng=np.random.default_rng(20261214)
    f=rng.normal(size=(90,12));y=rng.normal(size=(90,5))
    i,v,t=np.split(np.arange(90),[54,75])
    p,alpha=ridge(f,y,(i,v,t))
    a=standard(f,i);mu=y[i].mean(0)
    for j in range(5):
        coefs=np.array([np.linalg.solve(a[i].T@a[i]+k*np.eye(12),a[i].T@(y[i,j]-mu[j])) for k in ALPHAS])
        b=np.abs(a[v]@coefs.T+mu[j]-y[v,j,None]).mean(0).argmin()
        assert alpha[j]==ALPHAS[b]
        np.testing.assert_allclose(p[:,j],a[t]@coefs[b]+mu[j],atol=1e-9)

if __name__=="__main__":
    check()
