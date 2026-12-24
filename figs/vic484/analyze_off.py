# du0-offset check (Jiheng 1798149943): remainder = change - du0[IPR] - corr[IPR] (icorr buffers) vs the EOS internal-energy offset of the explicit du
# (gw_off_<n>.pt = [offset(du) before the solve, offset(du) after, offset(corr)], one per solve call). Block identified by matching the combine's return (gw_ret at_return == dU).
import sys, glob, torch
ng=3; dd, fd, cycle, start, dt, b, k, j = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
def jload(f):
    m=torch.jit.load(f,map_location="cpu"); out=[]
    for i in range(8):
        try: out.append(getattr(m,str(i)).double())
        except Exception: break
    return out
def col(t):
    kk=ng+k if t.shape[0]==54 else k; jj=ng+j if t.shape[1]==54 else j; off=ng if t.shape[-1]==106 else 0
    return t[kk,jj,off:off+100]
st=torch.load(start,map_location="cpu",weights_only=True)
D=[torch.load(f"{fd}/flux_c{cycle}_r0_s{s}.pt",map_location="cpu",weights_only=True)[b] for s in range(3)]
us=[st[b]["hydro_u"].double()[4,ng+k,ng+j,ng:ng+100]]+[x["hydro_u"].double()[4,ng+k,ng+j,ng:ng+100] for x in D]
W=[1.0,0.25,2/3]
offs=sorted(glob.glob(f"{dd}/gw_off_*.pt"), key=lambda p:int(p.split("_")[-1][:-3]))
rets=sorted(glob.glob(f"{dd}/gw_ret_*.pt"), key=lambda p:int(p.split("_")[-1][:-3]))
print(f"dt={dt:g} s, column (block {b}, k {k}, j {j}); {len(offs)} solve calls dumped")
vol=D[0]["coord.volume"].double()[ng+k,ng+j,ng:ng+100]
for s in range(3):
    du0=D[s]["icorr.du0"].double()[2,ng+k,ng+j,ng:ng+100]; corr=D[s]["icorr.corr"].double()[2,ng+k,ng+j,ng:ng+100]
    tend=(us[s+1]-us[s]) if s==0 else (us[s+1]-us[s]) - (0.75 if s==1 else 1/3)*(us[0]-us[s])   # W_s * du
    rem=tend - W[s]*(du0+corr)
    # identify this block's call: the ret dump whose at_return*W equals the tendency
    bestr=min(range(len(rets)), key=lambda n: float((W[s]*col(jload(rets[n])[1])-tend).abs().max()))
    # the offset dumps carry their own counter (blocks run in parallel): take the stage's six and keep the one that closes the budget
    cand=[n for n in range(len(offs)) if n//6==s]
    best=min(cand, key=lambda n: float((rem-W[s]*col(jload(offs[n])[0])).abs().max()))
    oin,oout,ocorr=[col(x) for x in jload(offs[best])]
    print(f"\nstage {s}: return dump {bestr} matches W*du_return to {float((W[s]*col(jload(rets[bestr])[1])-tend).abs().max()):.1e}; offset dump {best} (of the stage's six) closes best")
    print("| level | remainder (change - W(du0+corr) - RK avg) | W*offset(du_explicit) | difference | remainder/dt (J/m3/s) |"); print("|---|---|---|---|---|")
    for L in (55,56,57,58,59,60):
        print(f"| {L} | {float(rem[L]):+.5e} | {float(W[s]*oin[L]):+.5e} | {float(rem[L]-W[s]*oin[L]):+.2e} | {float(rem[L])/dt/W[s]:+.3f} |")
    print(f"max |remainder - W*offset| over the column: {float((rem-W[s]*oin).abs().max()):.2e}; column sum of V*remainder: {float((vol*rem).sum()):+.4e} J, of V*W*offset: {float((vol*W[s]*oin).sum()):+.4e} J")
