"""Optional software-only timing. Run in same directory as reconx_pilot.py.
This reruns training then measures one-at-a-time inference from an array of voltage changes.
No disk reads, display, USB communication, firmware or front-end checks in the timed step.
"""
import runpy,time,json,platform
globals().update({k:v for k,v in runpy.run_path('reconx_pilot.py').items() if not k.startswith('__')})
@torch.no_grad()
def one(d):
    x=d[:,:208]@basis[0].T
    r=abs(d[:,ii]-d[:,jj]);res=abs(d[:,:208]-x@J[:208].T)
    z=(np.log1p(100*np.c_[r,res])-mu)/sd
    pr=fn(torch.tensor(z,dtype=torch.float32)).softmax(1).numpy()[0]
    label=int(pr.argmax()) if pr.max()>.50 else 0
    if not label:
        score=r@belongs.T/26
        label=int(score.argmax()+1) if score.max()>limit else 0
    labels=np.array([label])
    gx=reconstruct(d,labels); ax=enhance(gx)
    err=mismatch(ax,d,labels)[0]
    return label,err,ax if err<=threshold else gx
for k in range(20):one(D[va[k:k+1]])
timings=[]
for k,idx in enumerate(test):
    d=D[idx:idx+1]
    t0=time.perf_counter_ns();lab,err,view=one(d);timings.append((time.perf_counter_ns()-t0)/1e6)
    assert lab==ph[k]
    np.testing.assert_allclose(err,mis[k],atol=.0001)
    np.testing.assert_allclose(view,shown[k:k+1],atol=.0001)
info=dict(arch=platform.machine(),threads=torch.get_num_threads(),n=len(timings),
          median_ms=float(np.median(timings)),p95_ms=float(np.percentile(timings,95)),max_ms=max(timings),
          count_over_100ms=int(np.sum(np.array(timings)>100)))
print(info)
with open('runtime.json','w') as h:json.dump(info,h,indent=2)
np.savetxt('latency_ms.csv',timings,header='elapsed_ms',comments='')
