"""Recompute per-frame errors and paired effects from saved images. Run in this folder."""
import numpy as np, json, csv
from pathlib import Path
from verify import main, read, values
main()
m=np.load('pilot_maps.npz',allow_pickle=False)
c=np.load('controls.npz',allow_pickle=False)
direct=np.load('direct.npy',allow_pickle=False)
truth=m['truth']; I=m['in_disk']; N=len(truth)//2
assert (truth[:N]==truth[N:]).all() and N==480
data=read('heldout.csv');challenge=read('challenge.csv')
assert np.array_equal(m['actual'],values(data,'actual'))
assert np.array_equal(m['pred'],values(data,'selected'))
assert np.array_equal(np.tile(m['ids'],2),values(data,'scene'))
assert np.array_equal(m['shown'],np.where(np.array(values(data,'flag'))[:,None]>0,m['selected'],m['enhanced']))
def nre(x,t):
    return np.linalg.norm((x-t)[:,I],axis=1)/np.linalg.norm(t[:,I],axis=1)
def corr(x,t):
    a=x[:,I].astype(float);b=t[:,I].astype(float)
    a-=a.mean(1,keepdims=True); b-=b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
def left(x):
    # fraction of total negative contrast on the left half of the displayed grid
    a=np.maximum(-x.reshape(-1,32,32),0)*I.reshape(32,32)
    return a[:,:,:16].sum((1,2))/a.sum((1,2))
for key,col in [('plain','fixed_nre'),('selected','selected_gn'),('enhanced','selected_ai'),('shown','display_nre')]:
    np.testing.assert_allclose(nre(m[key],truth),values(data,col),atol=3e-6)
for key in ['gn','ai']:
    np.testing.assert_allclose(nre(m['third_'+key],m['third']),values(challenge,key+'_nre'),atol=3e-6)
s=json.loads(Path('summary.json').read_text())
for k,src in [('repaired','oracle_gn'),('repaired_ai','oracle_ai')]:
    x=nre(c[k],truth[N:])
    np.testing.assert_allclose([np.mean(x),np.std(x,ddof=1),np.median(x)],s[src],atol=3e-6)
ms=np.loadtxt('latency_ms.csv',skiprows=1)
rt=json.loads(Path('runtime.json').read_text())
np.testing.assert_allclose(np.percentile(ms,[50,95,100]),[rt['median_ms'],rt['p95_ms'],rt['max_ms']])
assert len(ms)==rt['n']==960 and (ms>100).sum()==rt['count_over_100ms']
print('PASS: original/selected/AI/display maps, fallback, challenge and CPU timing')
sets={'healthy_gn':m['plain'][:N],'healthy_ai':m['ai_only'][:N],
      'fault_gn':m['plain'][N:], 'fault_ai':m['ai_only'][N:],
      'fault_direct':direct[N:], 'known_excl':c['deleted'],'known_excl_ai':c['deleted_ai'],
      'known_both':c['repaired'], 'known_both_ai':c['repaired_ai'],
      'found_gn':m['selected'][N:],'found_ai':m['enhanced'][N:], 'found_shown':m['shown'][N:],
      'all_direct':direct, 'all_fixed':m['plain'], 'all_selected':m['selected'],
      'all_ai':m['enhanced'],'all_shown':m['shown']}
metrics={}; out={};per=[]
for key,x in sets.items():
    t=truth[:len(x)]; e=nre(x,t).astype(float); r=corr(x,t); l=100*abs(left(x)-left(t))
    assert np.isfinite(e+r+l).all()
    metrics[key]=e
    out[key]=[float(np.mean(e)),float(np.std(e,ddof=1)),float(r.mean()),float(l.mean())]
    print(key,*(round(a,5) for a in out[key]))
    for j in range(len(x)):
        per.append((key,int(m['ids'][j%N]),'healthy' if key.startswith('healthy') or (key.startswith('all') and j<N) else 'faulty',e[j],r[j],l[j]))
with open('image_metrics.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['condition','scene','frame','nre','correlation','left_error_pp']);w.writerows(per)
# One bootstrap unit per test geometry. The same geometry is sampled for both methods.
rng=np.random.default_rng(406); idx=rng.integers(N,size=(5000,N))
effects={}
for baseline,method in [('fault_gn','found_gn'),('healthy_gn','healthy_ai'),('fault_direct','found_shown'),
                        ('known_excl','known_both'),('known_excl_ai','known_both_ai'),('all_fixed','all_shown'),
                        ('all_direct','all_shown'),('all_ai','all_shown')]:
    delta=(metrics[baseline]-metrics[method]).reshape(-1,N).mean(0)
    ci=np.quantile(delta[idx].mean(axis=1),[.025,.975])
    key=baseline+' minus '+method
    effects[key]=[float(delta.mean()),*ci.tolist()]
    print(key,effects[key])
Path('metrics.json').write_text(json.dumps(dict(metrics=out,paired_effects=effects),indent=2))
for lo,hi in [(40,50),(50,60)]:
    h=[r for r in data[:N] if lo<=float(r['snr_db'])<hi]
    print('healthy SNR',lo,hi,'n',len(h),'false positives',sum(int(r['selected'])!=0 for r in h))
