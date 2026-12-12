"""LOCAL packaging + validation of the official submission zip from a final-fit session result zip (no inference,
no data download; CPU seconds).  Reads only `submission/<phase>/<system>/*-pred.tsv` and `submission/<phase>_ids.json`
(ContextIDs of the input files, written by the session) from the session zip.
  python3 -I scripts/package_submission.py --zip runs_inbox/.../ff_r1_s1.zip --phase trial --system ens_mdeb_xlmrl --out results/submission
  python3 -I scripts/package_submission.py --zip runs_inbox/.../ff_test_s1.zip --phase test --out results/submission
--system auto (default) = configs/ff_final_system.json (refused while pending for --phase test).
Writes <out>/task05_<phase>_<system>.zip: the [lang]-[task]-pred.tsv files at the zip root, nothing else; checks: no
header, 3 (NN) / 2 (PV) tab-separated fields, finite numbers, ids == the input ids, all input sets present.  Then lists
the members (= unzip -Z1).  Upload it by hand on Codabench 17971 (practice: trial; evaluation: test, 5 submissions)."""
import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import ff, submission as SUB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True); ap.add_argument("--phase", choices=["trial", "test"], required=True)
ap.add_argument("--system", default="auto", choices=["auto"] + list(ff.SYSTEMS)); ap.add_argument("--out", required=True)
a = ap.parse_args()
system = a.system
if system == "auto":
    cfg = ff.load_config()
    bad = ff.system_ready(cfg)
    if bad and a.phase == "test":
        raise SystemExit("config not ready: " + "; ".join(bad))
    system = cfg["system"] if cfg["system"] != "pending" else "ens_mdeb_xlmrl"
    print(f"system from config: {system}" + (" (config pending: trial format check only)" if cfg["system"] == "pending" else ""))
pre = f"submission/{a.phase}/{system}/"
with zipfile.ZipFile(a.zip) as z:
    names = z.namelist()
    ids_name = next((n for n in (f"submission/{a.phase}_ids.json",) if n in names), None)
    if ids_name is None:
        raise SystemExit(f"{a.zip}: no submission/{a.phase}_ids.json (not a final-fit result zip for this phase?)")
    expected = json.loads(z.read(ids_name))
    members = sorted(n for n in names if n.startswith(pre) and n.endswith("-pred.tsv") and "/" not in n[len(pre):])
    if not members:
        raise SystemExit(f"{a.zip}: no {pre}*-pred.tsv (systems present: "
                         f"{sorted({n.split('/')[2] for n in names if n.startswith(f'submission/{a.phase}/') and n.count('/') >= 3})})")
    with tempfile.TemporaryDirectory() as td:
        files = []
        for n in members:
            p = Path(td) / Path(n).name
            p.write_bytes(z.read(n))
            key = p.name[: -len("-pred.tsv")]
            SUB.validate_file(p, expected[key])
            files.append(p)
        out = Path(a.out) / f"task05_{a.phase}_{system}.zip"
        SUB.build_zip(files, out)
counts = SUB.validate_zip(out, expected, require_all=True)
print(f"OK {out}  rows {counts}")
print("\n".join(zipfile.ZipFile(out).namelist()))
