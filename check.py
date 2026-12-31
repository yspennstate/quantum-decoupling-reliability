"""Independent small-matrix tests for the paper. Run with Python 3 and NumPy."""
import numpy as np, json, itertools as it
from fractions import Fraction as F
rng=np.random.default_rng(1262907)
def haar(n):
    z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    q,r=np.linalg.qr(z)
    return q*np.sign(np.diag(r).real)
def tr(a):
    return np.trace(a).real
def density(n):
    x=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    x=x@x.conj().T
    return x/tr(x)
def rt(x):
    a,b=np.linalg.eigh(x)
    assert min(a)>-1e-9
    return (b*np.sqrt(a.clip(0)))@b.conj().T
def cycles(p):
    count=0
    left=set(range(len(p)))
    while left:
        count+=1
        j=next(iter(left))
        while j in left:
            left.remove(j)
            j=p[j]
    return count
def dist(x,y):
    return len(x)-cycles(tuple(x.index(a) for a in y))
def weingarten():
    # Exhaust all surviving permutation pairs in the cubic and quartic bounds.
    counts=[]
    for p,gamma in [(3,(1,2,0)),(4,(1,0,3,2))]:
        a=list(it.permutations(range(p)))
        count=0
        for pi in a:
            if any(i==x for i,x in enumerate(pi)): continue
            for sig in a:
                count+=1
                u=dist(sig,gamma)+dist(sig,pi)
                v=p-cycles(sig)+dist(sig,pi)
                assert u>=dist(pi,gamma) and v>=p-cycles(pi)
                if p==4 and (pi,sig)!=(gamma,gamma):
                    assert (u>=2 and v>=2) or (u>=1 and v>=3)
        counts.append(count)
    return counts
def blockcheck(c=3,k=4,m=2,samples=5000):
    N=c*k
    rho=density(N*m)
    e=np.trace(rho.reshape(N,m,N,m),axis1=0,axis2=2)
    norm=np.kron(np.eye(N),np.linalg.inv(rt(e))/np.sqrt(m))
    b=norm@rho@norm
    h=b-np.eye(N*m)/(N*m)
    V=c*m/k*tr(h@h)
    target=V*(1-c**-2)/(1-N**-2)
    draws=[]
    for _ in range(samples):
        u=np.kron(haar(N),np.eye(m))
        x=c*m*np.trace((u@b@u.conj().T).reshape(c,k,m,c,k,m),axis1=1,axis2=4).reshape(c*m,c*m)
        y=x-np.eye(c*m)
        vals=np.linalg.eigvalsh(x)
        t=tr(y@y)/(c*m)
        t3=tr((x+np.eye(c*m))@y@y)/(c*m)
        assert t*t<=2*np.mean((np.sqrt(vals)-1)**2)*t3+1e-12
        draws.append(t)
    se=np.std(draws,ddof=1)/np.sqrt(samples)
    assert abs(np.mean(draws)-target)<6*se
    return dict(samples=samples,expectation=target,sample_mean=np.mean(draws),standard_error=se)
def hp(d,b,c,samples=1600):
    r=d*b//c
    assert r*c==d*b
    w=np.arange(1,b+1,dtype=float)**2
    w=w/w.sum()
    N=d*b
    n=c*d
    L=n/r
    out=[]
    for _ in range(samples):
        v=haar(N).reshape(c,r,d,b).transpose(3,1,0,2).reshape(b*r,n)
        h=v*np.repeat(np.sqrt(c*w),r)[:,None]
        x=h.conj().T@h
        assert np.max(abs(np.trace(x.reshape(c,d,c,d),axis1=0,axis2=2)/c-np.eye(d)))<1e-11
        y=x-np.eye(n)
        z=np.trace(y.reshape(c,d,c,d),axis1=1,axis2=3)/d
        out.append([tr(y@y)/n,tr(z@z)/c])
    expect=(c*c-1)/(N*N-1)*(N*np.dot(w,w)*np.array([d,1/d])-1)
    mean=np.mean(out,0)
    se=np.std(out,0,ddof=1)/np.sqrt(samples)
    assert np.all(abs(expect-mean)<6*se+1e-12)
    return dict(dimensions=[d,b,c,r],samples=samples,expectation=expect.tolist(),sample_mean=mean.tolist(),standard_error=se.tolist())
def split(samples=200):
    # Two positions, a noncommuting actual filler and independent test matrices.
    eye=np.eye(2)
    swap=np.eye(8).reshape(2,2,2,8).transpose(1,0,2,3).reshape(8,8)
    def embed(a,i):
        first=np.kron(eye,a)
        return first if i==1 else swap@first@swap.T
    err=0
    for _ in range(samples):
        eta,rho=density(2),density(4)
        rhoE=np.trace(rho.reshape(2,2,2,2),axis1=0,axis2=2)
        weights=rng.dirichlet([1,1])
        obs=[density(4),density(4)]
        z=[t-np.kron(eye,np.trace((np.kron(eta,eye)@t).reshape(2,2,2,2),axis1=0,axis2=2)) for t in obs]
        y=sum(embed(z[i],i) for i in range(2))
        xi=np.kron(eta,np.kron(eta,rhoE))
        omega=sum(weights[i]*embed(rho,i)@embed(np.kron(eta,eye),1-i) for i in range(2))
        a=tr((omega-xi)@y)
        val=sum(weights[i]*tr((rho-np.kron(eta,rhoE))@obs[i]) for i in range(2))
        cross=tr((omega+xi)@embed(z[0],0)@embed(z[1],1))
        err=max(err,abs(cross),abs(a-val))
        f=np.linalg.svd(rt(omega)@rt(xi),compute_uv=False).sum()
        assert a*a<=4*(1-f*f)*tr((omega+xi)@y@y)+1e-12
    assert err<1e-11
    return dict(samples=samples,max_residual=err)
def design():
    for n in range(1,101):
        c,k=2**n,4**n
        p=F(c+1,c*k+1)
        assert p+(1-p)/c==F(c+k,c*k+1)
    return 100
print(json.dumps(dict(permutation_pairs=weingarten(),exact_design_identities=design(),block=blockcheck(),
    hp=[hp(*t) for t in [(2,4,2),(3,4,2),(3,6,6),(4,8,4)]],split=split()),indent=2))

