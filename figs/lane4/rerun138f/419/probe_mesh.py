# probe: build a 2-block (nb2=2) Mesh from the dry gate deck and print buffer names/shapes needed by the checks
import os, sys, tempfile, yaml, torch
os.environ["DEVICE"] = sys.argv[2] if len(sys.argv) > 2 else "cpu"; os.environ["DEVICE_ID"] = "0"
import snapy
cfg = yaml.safe_load(open(os.path.join(sys.argv[1], "tests/test_reference_column.yaml")))
cfg["geometry"]["cells"].update(nx1=32, nx2=8, nx3=1); cfg["geometry"]["bounds"].update(x2min=0.0, x2max=3.2e3)
cfg["distribute"].update(nb2=2, nb3=1, blocks_per_process=2)
cfg["scalar"] = {"nvar": 2, "names": ["uniform", "pulse"], "upper-bound": 2e-3}; cfg["outputs"] = []; cfg["dynamics"]["riemann-solver"] = {"type": "hllc"}
cfg["dynamics"]["perturbation"] = True; cfg["dynamics"]["precision"] = "float32"
cfg["species"] = [sp for sp in cfg["species"] if sp["name"] == "dry"]; cfg.pop("reactions", None)
cfg["dynamics"]["reference-column"].pop("mass-fractions", None)
f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); yaml.safe_dump(cfg, f); f.close()
opts = snapy.MeshOptions.from_yaml(f.name); opts.blocks_per_process(2)
mesh = snapy.Mesh(opts)
print("nblocks", len(mesh.blocks))
for i, b in enumerate(mesh.blocks):
    x2v = b.buffer("coord.x2v"); print("block", i, "x2v owned", x2v[3:-3].tolist(), "x2f", b.buffer("coord.x2f")[3:-4].tolist())
    for name in ["scalar.F1", "scalar.F2", "scalar.D", "hydro.K_mass_dry_limited_1", "hydro.K_mass_dry_limited_2", "hydro.D"]:
        try: print("  ", name, tuple(b.buffer(name).shape), b.buffer(name).dtype)
        except Exception as e: print("  ", name, "ERR", str(e)[:80])
    print("  layout loc", b.get_layout().loc_of(i) if hasattr(b.get_layout(), "loc_of") else "-")
print("index", [n for n in dir(snapy) if n.startswith("kI")])
