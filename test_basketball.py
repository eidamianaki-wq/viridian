import sys

import numpy as np
import pandas as pd

import basketball_models as bm
import player_props as pp


def simulate(n=18, seed=3):
    rng = np.random.default_rng(seed)
    off, dfn, pc = rng.normal(0, 4, n), rng.normal(0, 4, n), rng.normal(0, 2, n)
    teams = [f"T{i:02d}" for i in range(n)]
    rows, gid, day = [], 0, pd.Timestamp("2026-06-01")
    for _ in range(2):
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                pace = 72 + pc[i] + pc[j] + rng.normal(0, 3)
                rh = 112 + 3 + off[i] - dfn[j] + rng.normal(0, 10)
                ra = 112 + off[j] - dfn[i] + rng.normal(0, 10)
                rows.append(dict(game_id=f"G{gid}", game_date=(day + pd.Timedelta(hours=8 * gid)).strftime("%Y-%m-%d"),
                                 home=teams[i], away=teams[j], home_pts=round(rh * pace / 100),
                                 away_pts=round(ra * pace / 100), pace=pace))
                gid += 1
    return pd.DataFrame(rows), off, dfn, pc


def main():
    checks = {}
    o, pu, u = bm.line_probs(5.0, 12.0, 3.0)
    checks["integer line: probs sum to 1, push>0"] = abs(o + pu + u - 1) < 1e-12 and pu > 0
    o, pu, u = bm.line_probs(5.0, 12.0, 3.5)
    checks["half line: no push"] = pu == 0 and abs(o + u - 1) < 1e-12
    o, pu, _ = bm.line_probs(0.0, 12.0, 0)
    checks["even game -> 50%"] = abs(o + pu / 2 - 0.5) < 1e-12
    o, pu, u = pp.dist_probs(12.0, 2.0, 12.0)
    checks["NB probs sum to 1"] = abs(o + pu + u - 1) < 1e-9
    d = pp._dist(10.0, 2.0)
    checks["NB mean=10, var=20"] = abs(d.mean() - 10) < 1e-9 and abs(d.var() - 20) < 1e-9
    checks["Poisson without overdispersion"] = abs(pp._dist(4.0, 1.0).var() - 4.0) < 1e-9

    games, off, dfn, pc = simulate()
    fit = bm.fit_bb(games)
    order = [fit.index[f"T{i:02d}"] for i in range(len(off))]
    ca = np.corrcoef(off, fit.off[order])[0, 1]
    cd = np.corrcoef(dfn, fit.dfn[order])[0, 1]
    cp = np.corrcoef(pc, fit.pace[order])[0, 1]
    print(f"home={fit.home:.2f} (true 3) corr_off={ca:.3f} corr_def={cd:.3f} corr_pace={cp:.3f} "
          f"sd_margin={fit.sd_margin:.1f} sd_total={fit.sd_total:.1f}")
    checks["home advantage recovered (±1.5)"] = abs(fit.home - 3) < 1.5
    checks["offence recovered (corr>0.8)"] = ca > 0.8
    checks["defence recovered (corr>0.8)"] = cd > 0.8
    checks["pace recovered (corr>0.7)"] = cp > 0.7
    checks["margin sd plausible (8-14)"] = 8 < fit.sd_margin < 14
    for k, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
