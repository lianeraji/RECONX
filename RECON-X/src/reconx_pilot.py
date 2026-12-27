"""Independent RECON-X design pilot. Run with python reconx_pilot.py.
This is a fresh simulation using the two architectures in the supplied report.
It uses the simplified point-electrode pyEIT model, no human or instrument data.
The paired comparison assumes the underlying target is stationary across scans.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, torch, csv, json, time, copy, sys, scipy
from torch import nn
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from pyeit import mesh
from pyeit.eit import fem,protocol
from pathlib import Path
from importlib.metadata import version
SEED=20261225
np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng(SEED)
Ntrain,Nval,Ntest=1920,288,480
N=Ntrain+Nval+Ntest
tr=np.arange(Ntrain); va=np.arange(Ntrain,Ntrain+Nval); te=np.arange(Ntrain+Nval,N)
S={'seed':SEED,'split':[Ntrain,Nval,Ntest], 'versions':{k:version(k) for k in ('numpy','scipy','torch','pyeit')}}
print(S,flush=True)
t0=time.monotonic()
def report(*a):print(round(time.monotonic()-t0,2),*a,flush=True)
a,k=[protocol.create(16,dist_exc=d,step_meas=d,parser_meas='std') for d in (1,5)]
def indexes(pro):
    return np.column_stack((np.repeat(pro.ex_mat,pro.meas_mat.shape[1],0),pro.meas_mat.reshape(-1,2)))
rows=np.vstack([indexes(a),indexes(k)])
mask=np.stack([np.ones(416,dtype=bool)]+[(rows!=i).all(1) for i in range(16)])
mask[0,208:]=False
assert (mask[1:,:208].sum(1)==156).all() and (mask[1:,208:].sum(1)==156).all()
def pairs(r):return tuple(sorted(r[:2]))+tuple(sorted(r[2:]))
lookup={pairs(row):i for i,row in enumerate(rows[:208])}
recip=[]
for key,i in lookup.items():
    j=lookup[key[2:]+key[:2]]
    if i<j: recip.append((i,j))
ii,jj=np.array(recip).T
assert len(ii)==104
belongs=(~mask[1:,ii]).astype(float)
assert (belongs.sum(1)==26).all()
# One matrix factorisation per conductivity field with multiple right-hand sides.
class Tank:
    def __init__(self,h):
        self.m=m=mesh.create(16,h0=h)
        self.c=m.node[m.element].mean(1)[:,:2]
        self.u=fem.Forward(m)
        self.b=np.zeros((m.n_nodes,16));self.b[m.el_pos]=np.eye(16)
        self.v0=self.solve(np.ones(m.n_elems))
        self.norm=np.abs(self.v0)
        assert np.allclose(self.v0[ii],self.v0[jj])
        report('nodes/elements',m.n_nodes,m.n_elems)
    def solve(self,sigma):
        self.u.assemble_pde(sigma)
        Z=splu(self.u.kg.tocsc()).solve(self.b)[self.m.el_pos]
        s,t,m,n=rows.T
        return (Z[m,s]-Z[m,t])-(Z[n,s]-Z[n,t])
f,g=Tank(.070),Tank(.105)
J=[]
for j,p in enumerate((a,k)):
    jac,v=fem.EITForward(g.m,p).compute_jac(perm=np.ones(g.m.n_elems))
    np.testing.assert_allclose(v,g.v0[208*j:208*(j+1)],atol=1e-10)
    J.append(-jac/np.abs(v[:,None]))
J=np.vstack(J)
axis=(np.arange(32)+.5)/16-1
xx,yy=np.meshgrid(axis,axis[::-1])
xy=np.c_[xx.ravel(),yy.ravel()]
inside=(xy**2).sum(1)<=1
to_pix=cKDTree(g.c).query(xy)[1]
to_elem=cKDTree(xy[inside]).query(g.c)[1]
def inverse(keep):
    # Compact dual form of the same regularized single step as the first experiment.
    j=J[keep];w=1/np.maximum(np.linalg.norm(j,axis=0),1e-10)
    return np.linalg.solve((j*w)@j.T+.1*np.eye(j.shape[0]),j*w).T
basis=[inverse(m) for m in mask]
def image(x):
    v=x[:,to_pix].copy();v[:,~inside]=0
    return v.astype('float32')
def reconstruct(dv,y):
    out=np.zeros((len(dv),1024),dtype='float32')
    for c in np.unique(y):
        sel=(y==c);out[sel]=image(dv[sel][:,mask[c]]@basis[c].T)
    return out
def model():
    params=[]
    for sign in (-1,1):
        params.append((sign*rng.uniform(.31,.44),rng.uniform(-.11,.11),
                       rng.uniform(.18,.29),rng.uniform(.27,.44),rng.uniform(-.37,.37),-rng.uniform(.18,.60)))
    return params
def target(points,pars,extra=False):
    x,y=points.T;v=np.zeros(len(points))
    for a0,b0,u,vv,angle,strength in pars:
        c,s=np.cos(angle),np.sin(angle);a=x-a0;b=y-b0
        v[((a*c+b*s)/u)**2+((-a*s+b*c)/vv)**2<=1]=strength
    if extra:v[x*x+(y-.10)**2<.14**2]=1.
    return v
def draw(pars,snr,extra=False):
    v=f.solve(1+target(f.c,pars,extra))
    sd=np.repeat(np.sqrt(np.mean(v.reshape(2,208)**2,axis=1)),208)*10**(-snr/20)
    ref=f.v0+rng.normal(size=416)*sd/4  # equivalent to averaging 16 noisy references
    obs=v+rng.normal(size=416)*sd
    return ref,obs,np.maximum(abs(ref),1e-8)
def balanced(n):
    ids=rng.permutation(n)%48
    return ids%16+1,ids//16
bad,kind=[np.concatenate(x) for x in zip(*(balanced(len(part)) for part in [tr,va,te]))]
snr=rng.uniform(40,60,N);pars=[model() for i in range(N)]
truth=np.zeros((N,1024),'float32');clean=np.zeros((N,416));corr=clean.copy()
for i in range(N):
    ref,v,den=draw(pars[i],snr[i]);truth[i]=target(xy,pars[i])
    clean[i]=(v-ref)/den
    hit=~mask[bad[i]];drive=(rows[:,:2]==bad[i]-1).any(1);sense=hit&~drive
    if kind[i]==0:v[hit]*=1+rng.normal(0,.25,hit.sum())
    elif kind[i]==1:
        v[drive]*=rng.uniform(.50,.85);v[sense]*=rng.uniform(.70,.95)
    else:
        v[drive]*=.02;v[sense]*=rng.normal(0,.25,sense.sum())
    corr[i]=(v-ref)/den
    if i%500==0:report('scene',i)
# Same shape, reference and noise for each healthy/faulty pair. Only one member
# of a pair gets corrupted. Splits are by shape, before any training or scaling.
D=np.vstack((clean,corr));Y=np.r_[np.zeros(N,int),bad];T=np.vstack((truth,truth))
train=np.r_[tr,tr+N];val=np.r_[va,va+N];test=np.r_[te,te+N]
G=D[:,:208]@basis[0].T
Gimg=image(G)
resid=abs(D[:,:208]-G@J[:208].T)
rr=abs(D[:,ii]-D[:,jj])
raw=rr@belongs.T/26
limit=np.quantile(raw[va].max(1),.99)
rule=np.where(raw.max(1)>limit,raw.argmax(1)+1,0)
features=np.log1p(100*np.c_[rr,resid])
mu=features[train].mean(0);sd=features[train].std(0).clip(min=1e-6)
feat=torch.tensor((features-mu)/sd,dtype=torch.float32)
class FaultNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(312,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,17))
    def forward(self,x):return self.f(x)
def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),
                         nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU())
class LungUNet(nn.Module):
    def __init__(self,c=16):
        super().__init__()
        self.d1,self.d2,self.m=block(1,c),block(c,2*c),block(2*c,4*c)
        self.u2,self.c2=nn.ConvTranspose2d(4*c,2*c,2,2),block(4*c,2*c)
        self.u1,self.c1=nn.ConvTranspose2d(2*c,c,2,2),block(2*c,c)
        self.out=nn.Conv2d(c,1,1);self.p=nn.MaxPool2d(2)
    def forward(self,x):
        a=self.d1(x);b=self.d2(self.p(a));m=self.m(self.p(b))
        u=self.c2(torch.cat([self.u2(m),b],1));v=self.c1(torch.cat([self.u1(u),a],1))
        return x+self.out(v)
def learn(net,x,t,criterion,epochs,name):
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    best=float('inf');log=[]
    S[name+'_parameters']=sum(p.numel() for p in net.parameters())
    report(name,S[name+'_parameters'])
    for epoch in range(epochs):
        net.train();trloss=[]
        for ids in rng.permutation(train).reshape(-1,64):
            opt.zero_grad();loss=criterion(net(x[ids]),t[ids])
            loss.backward();opt.step();trloss.append(loss.item())
        net.eval()
        with torch.no_grad():
            v=np.mean([criterion(net(x[b]),t[b]).item() for b in val.reshape(-1,64)])
        if v<best:best=v;save=copy.deepcopy(net.state_dict());ep=epoch+1
        log.append([float(np.mean(trloss)),float(v)])
        report(name,epoch+1,log[-1])
    net.load_state_dict(save)
    S[name+'_epoch']=ep;S[name+'_loss']=log
    torch.save(save,name+'.pt')
    return net
fn=learn(FaultNet(),feat,torch.tensor(Y,dtype=torch.long),nn.CrossEntropyLoss(),30,'FaultNet')
with torch.no_grad():prob=fn(feat).softmax(1).numpy()
only=np.where(prob.max(1)>.50,prob.argmax(1),0);pred=np.where(only!=0,only,rule)
S['rule_threshold']=float(limit)
for tag,det in [('rule',rule),('network',only),('combined',pred)]:
    matches=det[te+N]==bad[te]
    S[tag]={'correct':int(matches.sum()),'wrong_id':int((~matches&(det[te+N]!=0)).sum()),'missed':int((det[te+N]==0).sum()),'false_positive':int((det[te]!=0).sum()),'by_fault':[int(matches[kind[te]==j].sum()) for j in range(3)]}
    report(tag,S[tag])
# Training targets for the postprocessor have clean or correctly masked inputs.
oracle=reconstruct(D,Y)
def tensor(im):return torch.from_numpy(im.reshape(-1,1,32,32)).contiguous(memory_format=torch.channels_last)
# Snapshot for a matched additional comparator. Neither call advances the RNG.
before_unet_numpy=copy.deepcopy(rng.bit_generator.state)
before_unet_torch=torch.get_rng_state()
ln=learn(LungUNet().to(memory_format=torch.channels_last),tensor(oracle),tensor(T),nn.MSELoss(),12,'LungUNet')
@torch.no_grad()
def enhance(x):
    out=np.concatenate([ln(tensor(batch)).numpy().reshape(-1,1024) for batch in np.array_split(x,max(1,len(x)//48))])
    out[:,~inside]=0
    return out
def nre(im,t):return np.linalg.norm((im-t)[:,inside],axis=1)/np.linalg.norm(t[:,inside],axis=1)
def score(x,t,key):
    a=nre(x,t);S[key]=[float(a.mean()),float(a.std(ddof=1)),float(np.median(a))]
    report(key,S[key]);return a
def mismatch(x,d,selected):
    out=[]
    for m,meas,label in zip(x,d,selected):
        z=g.solve(np.maximum(.05,1.+m[inside][to_elem]).astype(float))
        act=mask[label];fit=((z-g.v0)/g.norm)[act]
        v=meas[act];out.append(np.linalg.norm(fit-v)/max(1e-8,np.linalg.norm(v)))
    return np.array(out)
threshold=np.quantile(mismatch(enhance(Gimg[va]),D[va],Y[va]),.95)
S['consistency_limit']=float(threshold)
# Only held-out data are evaluated below.
ph=pred[test];pgn=reconstruct(D[test],ph);pai=enhance(pgn)
plain=Gimg[test];naive=enhance(plain);tt=T[test]
mis=mismatch(pai,D[test],ph);ok=mis<=threshold;shown=np.where(ok[:,None],pai,pgn)
n0=score(plain,tt,'combined_fixed')
nr=score(reconstruct(D[test],rule[test]),tt,'combined_rules_gn')
ng=score(pgn,tt,'combined_selected_gn')
ni=score(pai,tt,'combined_selected_ai')
nf=score(shown,tt,'combined_display')
score(plain[:Ntest],truth[te],'healthy_gn');score(naive[:Ntest],truth[te],'healthy_ai')
score(plain[Ntest:],truth[te],'bad_gn');score(naive[Ntest:],truth[te],'bad_ai')
score(oracle[te+N],truth[te],'oracle_gn');score(enhance(oracle[te+N]),truth[te],'oracle_ai')
score(pgn[Ntest:],truth[te],'bad_selected_gn');score(pai[Ntest:],truth[te],'bad_selected_ai');score(shown[Ntest:],truth[te],'bad_display')
S['flag_healthy']=int((~ok[:Ntest]).sum());S['flag_bad']=int((~ok[Ntest:]).sum())
S['healthy_better']=int((nre(naive[:Ntest],truth[te])<n0[:Ntest]).sum())
S['flag_unmasked']=int((mismatch(naive[Ntest:],corr[te],np.zeros(Ntest,int))>threshold).sum())
# Independent contrast challenge on held-out shapes, with an unseen third object.
odd=np.zeros((Ntest,416));ot=np.zeros((Ntest,1024),'float32')
for i,b in enumerate(te):
    ref,v,den=draw(pars[b],snr[b],True);odd[i]=(v-ref)/den;ot[i]=target(xy,pars[b],True)
og=reconstruct(odd,np.zeros(Ntest,int));oa=enhance(og)
egn=score(og,ot,'third_gn');eai=score(oa,ot,'third_ai')
om=mismatch(oa,odd,np.zeros(Ntest,int))
S['flag_third']=int((om>threshold).sum())
S['worse_passed']=int(((om<=threshold)&(eai>egn)).sum())
S['worse_third']=int((eai>egn).sum())
S['wrong_accept']=int(((mis<=threshold)&(ni>ng)).sum())
report('flags',[(k,v)for k,v in S.items()if k.startswith(('flag','worse','wrong'))])
Path('summary.json').write_text(json.dumps(S,indent=2))
with open('heldout.csv','w',newline='') as fcsv:
    w=csv.writer(fcsv)
    w.writerow(['scene','fault_class','actual','rule','network','selected','snr_db','fixed_nre','rule_gn','selected_gn','selected_ai','display_nre','relative_residual','flag'])
    for i,q in enumerate(test):
        b=q%N
        w.writerow([b,['noise','attenuation','open'][kind[b]] if Y[q] else 'healthy',Y[q],rule[q],only[q],ph[i],snr[b],n0[i],nr[i],ng[i],ni[i],nf[i],mis[i],int(not ok[i])])
with open('challenge.csv','w',newline='') as fd:
    w=csv.writer(fd);w.writerow(['scene','gn_nre','ai_nre','relative_residual','flag'])
    for j,b in enumerate(te):w.writerow([b,egn[j],eai[j],om[j],int(om[j]>threshold)])
np.savez_compressed('pilot_maps.npz',truth=tt,plain=plain,ai_only=naive,selected=pgn,enhanced=pai,shown=shown,third=ot,third_gn=og,third_ai=oa,third_mismatch=om,mismatch=mis,actual=Y[test],pred=ph,kind=kind[te],ids=te,in_disk=inside,mu=mu,sd=sd)
report('complete')
