import json, os
from pathlib import Path
code=json.loads(Path('appendix_listings.json').read_text())
os.chdir(Path(__file__).resolve().parent)
import numpy as np
exec(code[-1])
assert (hits,len(bad),alarms,len(good))==(474,480,2,480)
exec(Path('reconx_sim.py').read_text().split('# choose lambda')[0])
old=measure; original=recon
rng=np.random.default_rng(107);lam=0.1
bad=7
exec(code[0]);exec(code[1])
rng=np.random.default_rng(107)
va,vs=old(A,rng,7),old(S,rng,7)
np.testing.assert_allclose(va,dA);np.testing.assert_allclose(vs,dS)
np.testing.assert_allclose(original(A["J"],va,kA,lam),x1)
np.testing.assert_allclose(original(np.vstack([A["J"],S["J"]]),np.r_[va,vs],np.r_[kA,kS],lam),x2)
np.testing.assert_allclose([error,correlation], [np.linalg.norm(x2-truth)/np.linalg.norm(truth), np.corrcoef(x2,truth)[0,1]])
print('PASSED A.1, A.2, A.6')
txt=Path('reconx_pilot.py').read_text()
exec(txt.split('G=D[:,:208]')[0])
exec(code[2]);exec(code[3])
fn=FaultNet();fn.load_state_dict(torch.load('FaultNet.pt',map_location='cpu',weights_only=True));fn.eval()
ln=LungUNet().to(memory_format=torch.channels_last);ln.load_state_dict(torch.load('LungUNet.pt',map_location='cpu',weights_only=True));ln.eval()
Gimg=image(G)
exec('def tensor(im)'+txt.split('def tensor(im)')[1].split('ln=learn(')[0])
exec('def enhance(x):'+txt.split('def enhance(x):')[1].split('def nre')[0])
with torch.no_grad():
    exec(code[4])
m=np.load('pilot_maps.npz')
np.testing.assert_array_equal(ph,m['pred']);np.testing.assert_allclose(shown,m['shown'],atol=1e-6)
print('PASSED A.3–A.5: all predicted electrode IDs and all displayed pixels match the saved test run.')
