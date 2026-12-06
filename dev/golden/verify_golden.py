"""
Checks that the Python reference (dev/reference/python) reproduces the golden values in this
environment (numpy and scipy only; the stored series_*.csv replace the simulated series).

Runs make_golden.py with two changes: the series are read from series_*.csv instead of being
simulated (that needs numba and pandas), and the values are compared with golden_values.csv
instead of being written.

  cd dev/golden && python verify_golden.py
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "make_golden.py"), encoding="utf-8").read()

SERIES = '''series = {name: np.loadtxt(os.path.join(HERE, f"series_{name}.csv"))
          for name in ("iidn300", "garch500", "nlma300", "smi")}
'''
COMPARE = '''
gold = {}
with open(os.path.join(HERE, "golden_values.csv"), newline="") as f:
    for r in csv.DictReader(f):
        gold[(r["case"], r["quantity"])] = float(r["value"])
bad, worst = [], 0.0
for r in rows:
    key = (r["case"], r["quantity"])
    if key not in gold:
        bad.append(("missing in golden_values.csv",) + key)
        continue
    g, v = gold[key], r["value"]
    rel = abs(v - g) / max(1.0, abs(g))
    worst = max(worst, rel)
    if rel > 1e-8:
        bad.append((f"rel. diff {rel:.1e}",) + key)
print(f"{len(rows)} quantities recomputed, {len(gold)} golden; largest relative difference {worst:.1e}")
for b in bad[:30]:
    print("  MISMATCH", *b)
print("OK: the reference reproduces the golden values" if not bad else f"{len(bad)} MISMATCHES")
sys.exit(1 if bad else 0)
'''

start = src.index("series = {")
end = src.index("# -----------------------------------------------------------------------------"
                " regression test")
src = src[:start] + SERIES + "\n\n" + src[end:]
src = src.replace("import pandas as pd\n", "")
src = "\n".join(line for line in src.splitlines() if not line.startswith("import dgps")) + "\n"
src = src[:src.index("out = pd.DataFrame(rows)")] + COMPARE
for line in src.splitlines():                       # the run must not write anything
    assert "np.savetxt" not in line and ".to_csv(" not in line, line
exec(compile(src, "make_golden.py (verification run)", "exec"),
     {"__name__": "__verify__", "__file__": os.path.join(HERE, "make_golden.py"), "csv": csv, "sys": sys})
