import sys, json
sys.path.insert(0, "momentum")
import engine as E, strat_breakout as SB
P = dict(entry_n=60, exit_frac=0.5, stop_atr=2.5, trail_atr=3.0)
mkt = E.load_market(end=SB.IS_END)
E.check_no_lookahead(lambda: SB.DonchianBreakout(**P), mkt, "2014-06-30", start="2010-01-01")
print("lookahead check passed")
res, s, txt, paths = SB.run_chosen(mkt, P)
print(txt)
log, vx = E.run_velox(paths["portfolio"], paths["leverage"], paths=10000, k_min=0.1, k_max=3, k_step=0.1)
print(str(log)[-3000:])
print(type(vx))
