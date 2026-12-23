"""Cap depth of every day-6 column at both N2 thresholds, no minimum depth (Jiheng 1798000587: the
release index's depth_thr1e5 is the 567 set's depth and 0 elsewhere, depth_thr05 is -1 outside the
5,494 set).  Same N2 and same consecutive-from-the-top count as capped_columns.py, in the row order of
day6_all13824_profiles.npz.  Usage: python depths_all.py <nc> <all13824_profiles.npz> <out.csv>"""
import sys, os
import numpy as np, netCDF4 as nc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_advlim as al
G = 22.0
d = nc.Dataset(sys.argv[1]); ref = np.load(sys.argv[2]); out = sys.argv[3]
x1 = np.asarray(d["x1"]); rho = np.asarray(d["rho"][0]); p = np.asarray(d["press"][0])
gases = {g: np.asarray(d[g][0]) for g in al.GASES}; clouds = {c: np.asarray(d[c][0]) for c in al.CONDENSATES if c in d.variables}
ysum = sum(gases.values()) + sum(clouds.values()); ydry = 1.0 - ysum
rmix = (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
cvg = al.CV_R_GAS * (ydry / al.MOLAR["dry"] + sum(y / al.MOLAR[g] for g, y in gases.items())) * al.RU * 1e3
T = p / (rho * rmix); cp = cvg + rmix; z = x1 - x1[0]; dTdz = np.gradient(T, z, axis=0); N2 = G / T * (dTdz + G / cp)
nk = T.shape[0]
def depth_at(thr):
    stable = N2 > thr; depth = np.zeros(T.shape[1:], int)
    for k in range(nk - 1, -1, -1):
        still = (depth == (nk - 1 - k)) & stable[k]; depth[still] += 1
    return depth
J, I = ref["j"], ref["i"]
d05, d1 = depth_at(0.5e-5)[J, I], depth_at(1e-5)[J, I]
# consistency with the release arrays where they are filled
assert np.array_equal(d1[ref["depth_thr1e5"] > 0], ref["depth_thr1e5"][ref["depth_thr1e5"] > 0])
assert np.array_equal(d05[ref["depth_thr05"] >= 0], ref["depth_thr05"][ref["depth_thr05"] >= 0])
assert (ref["depth_thr1e5"] > 0).sum() == (d1 >= 7).sum() and (ref["depth_thr05"] >= 0).sum() == (d05 >= 7).sum()
with open(out, "w") as f:
    f.write("row,j,i,depth_thr05,depth_thr1e5\n")
    for r in range(len(J)): f.write(f"{r},{J[r]},{I[r]},{d05[r]},{d1[r]}\n")
h1 = np.bincount(d1); h05 = np.bincount(d05)
print("rows", len(J), "| 1e-5: depth>=7", int((d1 >= 7).sum()), "depth 1-6", int(((d1 >= 1) & (d1 <= 6)).sum()), "depth 0", int((d1 == 0).sum()), "hist", h1.tolist())
print("0.5e-5: depth>=7", int((d05 >= 7).sum()), "depth 1-6", int(((d05 >= 1) & (d05 <= 6)).sum()), "depth 0", int((d05 == 0).sum()), "hist", h05.tolist())
# the 200 random rows: which rows? taken from the sample index if given
