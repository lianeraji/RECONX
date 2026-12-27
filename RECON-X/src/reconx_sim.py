"""RECON-X design-stage simulation (software only, no hardware data).
Requires: pip install pyeit numpy matplotlib
Question: if one of 16 electrodes is faulty, what does correct exclusion of its readings recover?
The faulty electrode is assumed KNOWN (ideal detector); detection itself is not simulated."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyeit.mesh as mesh
from pyeit.eit import protocol, fem
from pyeit.mesh.wrapper import PyEITAnomaly_Circle

# inclusions at half the background conductivity (moderate ventilation-like contrast)
LUNGS = [PyEITAnomaly_Circle(center=[-0.42, 0.0], r=0.27, perm=0.5),
         PyEITAnomaly_Circle(center=[0.42, 0.0], r=0.27, perm=0.5)]
fine = mesh.create(16, h0=0.045)      # generates data
coarse = mesh.create(16, h0=0.08)     # reconstructs (avoids the "inverse crime")

def true_delta(m):
    c = m.node[m.element].mean(axis=1)[:, :2]
    d = np.zeros(len(c))
    for a in LUNGS:
        d[np.linalg.norm(c - np.array(a.center[:2]), axis=1) < a.r] = 0.5 - 1.0
    return d

def prepare(skip):
    p = protocol.create(16, dist_exc=skip + 1, step_meas=skip + 1, parser_meas="std")
    f = fem.EITForward(fine, p)
    v0 = f.solve_eit(perm=np.ones(fine.n_elems))
    v1 = f.solve_eit(perm=mesh.set_perm(fine, anomaly=LUNGS, background=1.0).perm)
    g = fem.EITForward(coarse, p)
    J, vm = g.compute_jac(perm=np.ones(coarse.n_elems))
    drive = np.repeat(p.ex_mat, p.meas_mat.shape[1], axis=0)
    meas = p.meas_mat.reshape(-1, p.meas_mat.shape[-1])[:, :2]
    used = np.hstack([drive, meas])          # the four electrodes of each reading
    return dict(v0=v0.real, v1=v1.real, J=-(J / np.abs(vm)[:, None]).real, used=used)

A, S = prepare(0), prepare(4)
truth = true_delta(coarse)

def measure(P, rng, bad=None, snr_db=60):
    sd = np.sqrt(np.mean(P["v1"] ** 2)) * 10 ** (-snr_db / 20)
    v0 = P["v0"] + rng.normal(0, sd, P["v0"].size)
    v1 = P["v1"] + rng.normal(0, sd, P["v1"].size)
    if bad is not None:                      # simplified contact fault in the current frame
        hit = np.any(P["used"] == bad, axis=1)
        v1[hit] *= 1 + rng.normal(0, 0.3, hit.sum())
    return (v1 - v0) / np.abs(v0)

def recon(J, dv, keep, lam):
    Jk, d = J[keep], dv[keep]
    H = Jk.T @ Jk
    R = np.diag(np.diag(H) ** 0.5)
    return np.linalg.solve(H + lam * R, Jk.T @ d)

def scores(x):
    return (np.linalg.norm(x - truth) / np.linalg.norm(truth), np.corrcoef(x, truth)[0, 1])

# choose lambda once, on clean adjacent data, then keep it fixed
lams = np.logspace(-3, 1, 33)
rng = np.random.default_rng(0)
dvc = measure(A, rng)
lam = min(lams, key=lambda l: scores(recon(A["J"], dvc, np.ones(len(dvc), bool), l))[0])

res = {k: [] for k in ["clean", "fault", "excl", "excl_alt", "skip_clean"]}
kept, extra = [], []
for bad in range(16):
    for seed in range(10):
        rng = np.random.default_rng(1000 * bad + seed)
        allA = np.ones(A["v0"].size, bool)
        res["clean"].append(scores(recon(A["J"], measure(A, rng), allA, lam)))
        res["skip_clean"].append(scores(recon(S["J"], measure(S, rng), np.ones(S["v0"].size, bool), lam)))
        dA, dS = measure(A, rng, bad), measure(S, rng, bad)
        kA = ~np.any(A["used"] == bad, axis=1); kS = ~np.any(S["used"] == bad, axis=1)
        res["fault"].append(scores(recon(A["J"], dA, allA, lam)))
        res["excl"].append(scores(recon(A["J"], dA, kA, lam)))
        res["excl_alt"].append(scores(recon(np.vstack([A["J"], S["J"]]), np.r_[dA, dS], np.r_[kA, kS], lam)))
        kept.append(kA.sum()); extra.append(kS.sum())
print("lambda", lam, "adj n", A["v0"].size, "skip n", S["v0"].size, "kept", set(kept), "extra", set(extra))
for k, v in res.items():
    v = np.array(v); print(k, v.mean(0).round(3), v.std(0).round(3))
for n, P in (("adj", A), ("skip4", S)):
    a = np.abs(P["v0"]); print(n, "dyn range", round(a.max() / a.min(), 1))

# figure
rng = np.random.default_rng(3); bad = 4
allA = np.ones(A["v0"].size, bool)
dc, dA, dS = measure(A, rng), measure(A, rng, bad), measure(S, rng, bad)
kA = ~np.any(A["used"] == bad, axis=1); kS = ~np.any(S["used"] == bad, axis=1)
imgs = [("(a) Reference", truth), ("(b) No fault", recon(A["J"], dc, allA, lam)),
        ("(c) Fault, kept", recon(A["J"], dA, allA, lam)), ("(d) Fault, excluded", recon(A["J"], dA, kA, lam)),
        ("(e) Excluded + skip-4", recon(np.vstack([A["J"], S["J"]]), np.r_[dA, dS], np.r_[kA, kS], lam))]
fig, ax = plt.subplots(1, 5, figsize=(12, 3))
x, y, t = coarse.node[:, 0], coarse.node[:, 1], coarse.element
vm = np.abs(truth).max()
for a, (title, im) in zip(ax, imgs):
    pc = a.tripcolor(x, y, t, im, cmap="RdBu_r", vmin=-vm, vmax=vm)
    e = coarse.node[coarse.el_pos]
    a.plot(e[:, 0], e[:, 1], "k.", ms=5)
    if title[:3] in ("(c)", "(d)", "(e)"):
        a.plot(*e[bad, :2], "yo", ms=9, mec="k")
    a.set_title(title, fontsize=11); a.set_aspect("equal"); a.axis("off")
fig.colorbar(pc, ax=ax, shrink=0.7, label="conductivity change")
fig.savefig("sim.png", dpi=200, bbox_inches="tight")
