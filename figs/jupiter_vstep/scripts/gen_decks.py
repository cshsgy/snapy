"""Arm decks for the Jupiter vertical-step-limit round, from examples/jupiter_gcm.yaml on main ebd8d2ac.
Common: blocks_per_process 6, rk3, eager, nlim -1, tlim 86400 (one simulated day from the loaded state), no outputs.
ctl045: cfl 0.45, no filter (the control's own step).  f15_<sed>_adv<x>: acoustic-filter on, cfl 1.5, integration/implicit-advection-cfl x, sedimentation on or removed."""
import re, sys, copy, yaml
src = sys.argv[1]; out = sys.argv[2]
base = yaml.safe_load(open(src))
def common(d):
    d['distribute']['blocks_per_process'] = 6
    intg = d['integration']; intg['type'] = 'rk3'; intg['execution'] = 'eager'; intg['nlim'] = -1; intg['tlim'] = 86400.; intg['ncycle_out'] = 100
    d['outputs'] = [{'type': 'netcdf', 'variables': ['prim'], 'dt': 1.e9}]
    return d
arms = {}
d = common(copy.deepcopy(base)); d['integration']['cfl'] = 0.45; arms['ctl045'] = d
for sed in ('sedon', 'sedoff'):
    for adv in (1.0, 1.25, 1.5, 2.0):
        d = common(copy.deepcopy(base)); d['integration']['cfl'] = 1.5; d['integration']['implicit-advection-cfl'] = adv
        d['dynamics']['acoustic-filter'] = True
        if sed == 'sedoff': d.pop('sedimentation', None)
        arms[f'f15_{sed}_adv{adv:g}'] = d
for name, d in arms.items():
    with open(f'{out}/{name}.yaml', 'w') as f: yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None, width=200)
print(' '.join(arms))
