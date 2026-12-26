# Old rule with the limit on the net flux: smooth profiles and lasting wind

Saved before the first run. Runs that so far exist only without the limit are repeated with `RULE=D LIM=1`. Settings, seeds and steps are those of the saved runs. No limit is new and none is changed.

**What was known:** all results of these cases without the limit, among them the failures of S2, S3 and S4; and that rules K, B and P never triggered the limit in the lasting wind. So I expect the limit not to act there.

## Smooth profiles
Criteria S1 to S4 of `RULE5.md` (SHA-256 `e6c8be0628159c2a3530ec1cc3b4704fca619267c217d5b6c51482e106ab0ff2`, at `976f10af5bddff72af72983d7ad758aa8bd7b9d0`), unchanged:
- S1 space order of A at gate 0 at least 1.8 on the two finest pairs;
- S2 that order at most 0.5 below A without the closure;
- S3 total error at most 1.1 times A without the closure, and at most 1.1 times today's solve;
- S4 total error at most 1.1 times A at gate 0.01.

All 240 runs of A are repeated with the limit: closure at gate 0, at gate 0.01, and off. The runs of today's solve and of the explicit scheme have no net-flux limit and are taken from the saved set. Scored twice: with every A run limited, and with only A at gate 0 limited against the saved references. Closure at `bede14e9930a65ac6919b5128e00b9555191436a`, as in the saved runs. Case G (gravity) is repeated for A and is reported, not scored, as before.

## Lasting wind
Criteria of `../RULE4.md`, section 2, unchanged: control runs first; validity V1 to V5; S1, S2 and SMALL per seed. All 81 contact runs and all 72 control runs of A are repeated with the limit. Today's solve is taken from the saved runs. Design A needs the closure; the runs without it are reported beside the others.

## Reported for every run
- Solves in which the limit scales a transfer at all, and cells where it takes out more than 1e-14 of the density.
- Whether the result equals the saved one to the last bit, and if not, the change in each error.
- Every failure, as it is. Nothing is tuned.
