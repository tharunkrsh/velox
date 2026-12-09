"""Step 4: VELOX Monte Carlo on the PRIMARY's exports.
Usage: python momentum/run_velox_primary.py <label> [funded_days] [resampler] [k_max]
labels: oos_mtm | full_mtm_incl_is | full_portfolio_incl_is | oos_roundtrips_stopbound | oos_portfolio
Output: out/velox_<primary>_<label>_<days>d[_regime].{json,html,log.txt}"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

OUT = HERE / "out"
primary = json.loads((OUT / "selection_is.json").read_text())["primary"]
lev = OUT / f"{primary}_oos_leverage.yaml"
RUNS = {
    "oos_mtm": (OUT / f"{primary}_oos_mtm.csv", "mae"),
    "full_mtm_incl_is": (OUT / f"{primary}_full_2008_2026_mtm.csv", "mae"),
    "full_portfolio_incl_is": (OUT / f"{primary}_full_2008_2026_portfolio.csv", "mae"),
    "oos_roundtrips_stopbound": (OUT / f"{primary}_oos_roundtrips.csv", "stop_bound"),
    "oos_portfolio": (OUT / f"{primary}_oos_portfolio.csv", "mae"),
}
label = sys.argv[1]
days = int(sys.argv[2]) if len(sys.argv) > 2 else 126
resampler = sys.argv[3] if len(sys.argv) > 3 else "stationary"
k_max = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
csv, mode = RUNS[label]
name = f"velox_{primary}_{label}_{days}d" + ("_regime" if resampler == "regime" else "")
log, vx = E.run_velox(csv, lev, paths=10000, k_min=0.1, k_max=k_max, k_step=0.1, intratrade=mode,
                      funded_days=days, json_out=OUT / f"{name}.json", html_out=OUT / f"{name}.html",
                      extra=["--resampler", resampler])
(OUT / f"{name}.log.txt").write_text(log)
print(log[-6000:])
