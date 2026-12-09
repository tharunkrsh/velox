"""Collect the VELOX JSON outputs of run_velox_primary.py into one markdown table
(out/velox_tables.md). Run after the VELOX runs finish."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
KS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0]


def rows(path):
    d = json.loads(path.read_text())
    grid = {round(g["k"], 2): g for g in d["grid"]}
    bys = {round(b["k"], 2): b for b in d["funded"]["by_size"]}
    out = []
    for k in KS:
        if k not in grid:
            continue
        g, b = grid[k], bys[k]
        out.append(f"| {k:.1f} | {k*0.25:.3f}% | {b['p_payout']['p']:.1%} | {b['p_breach_before_payout']['p']:.1%} | "
                   f"{g['p_funded_breach']['p']:.1%} | {g['mean_payouts']:.2f} | {b['ev']:+,.0f} |")
    rec = d["recommendation"]
    safe = [r for r in rec["rationale"] if r.startswith("Largest size")]
    return d, out, rec, safe


def main():
    md = ["# VELOX results for the primary (breakout), preset samuel-instant-100k, start balance 99,953.90,"
          " fee 0, monthly fee 190, 10,000 paths", ""]
    for f in sorted(OUT.glob("velox_breakout_*.json")):
        d, rs, rec, safe = rows(f)
        md += [f"## {f.stem}", "",
               f"VELOX EV-max k = {rec['k']} (EV {rec['ev']:+,.0f}); EV at k=1 {rec['ev_current']:+,.0f}. " + " ".join(safe),
               "", "| k | risk/trade | P(payout in horizon) | P(breach before payout) | P(breach in horizon) | E[payouts] | EV |",
               "|---|---|---|---|---|---|---|"] + rs + [""]
        if d.get("warnings"):
            md += ["Warnings: " + "; ".join(str(w) for w in d["warnings"]), ""]
    (OUT / "velox_tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
