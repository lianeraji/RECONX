"""Importing benchmark runs the original pilot and measures the frozen models first.
Then use the same split to compare deletion, alternative measurements, and AI.
Run in a fresh directory. The results in the working directory are overwritten.
"""
import benchmark as p
import numpy as np
import json
import csv
import torch
from pathlib import Path

# Only the fault-present member of each pair, with true fault identity.
rows = p.te + p.N
targets = p.truth[p.te]
data = p.D[rows]
deleted = np.zeros_like(targets)
for e in range(1,17):
    keep = p.mask[e].copy()
    keep[208:] = False
    assert keep.sum() == 156
    take = p.Y[rows] == e
    deleted[take] = p.image(data[take][:, keep] @ p.inverse(keep).T)
repaired = p.oracle[rows]
np.savez_compressed('controls.npz', deleted=deleted, deleted_ai=p.enhance(deleted),
                    repaired=repaired, repaired_ai=p.enhance(repaired))

# A second network with the same architecture, optimizer, data order and initialization.
# It learns directly from fixed adjacent images, including uncorrected faults.
p.rng.bit_generator.state = p.before_unet_numpy
torch.set_rng_state(p.before_unet_torch)
direct = p.learn(p.LungUNet().to(memory_format=torch.channels_last),
                 p.tensor(p.Gimg),p.tensor(p.T),p.nn.MSELoss(),12,'Direct')
with torch.no_grad():
    raw = np.concatenate([direct(p.tensor(x)).numpy().reshape(-1,1024)
                          for x in np.array_split(p.Gimg[p.test],20)])
raw[:,~p.inside] = 0
np.save('direct.npy',raw)
out={'epoch':p.S['Direct_epoch'], 'loss':p.S['Direct_loss']}
Path('direct.json').write_text(json.dumps(out,indent=2))
print('Direct on faulty frames, mean NRE',p.nre(raw[p.Ntest:],targets).mean(),flush=True)
