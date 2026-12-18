import sys

import numpy as np
import pandas as pd

import football_models as fm


def simulate(n_teams=20, seasons=3, home=0.25, rho=-0.08, seed=1):
    rng = np.random.default_rng(seed)
    att = rng.normal(0, 0.3, n_teams); att -= att.mean()
    dfn = rng.normal(0, 0.3, n_teams)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    rows, day = [], pd.Timestamp("2023-08-01")
    for _ in range(seasons):
        for i in range(n_teams):
            for j in range(n_teams):
                if i == j:
                    continue
                lam, mu = np.exp(home + att[i] - dfn[j]), np.exp(att[j] - dfn[i])
                m = fm.score_matrix(lam, mu, rho)
                k = rng.choice(m.size, p=m.ravel())
                hg, ag = divmod(int(k), m.shape[1])
                rows.append(dict(match_date=day.strftime("%Y-%m-%d"), home_team=teams[i], away_team=teams[j],
                                 home_goals=hg, away_goals=ag, ht_home_goals=np.nan, ht_away_goals=np.nan))
                day += pd.Timedelta(hours=10)
    return pd.DataFrame(rows), att, dfn, home, rho


def main():
    checks = {}
    m = fm.score_matrix(1.6, 1.1, -0.06)
    mk = {(x["market"], x["selection"], x["line"]): x for x in fm.markets_from_matrix(m)}
    ph, pdr, pa = (mk[("1X2", s, 0.0)]["prob"] for s in "HDA")
    checks["matrix sums to 1"] = abs(m.sum() - 1) < 1e-9
    checks["1X2 sums to 1"] = abs(ph + pdr + pa - 1) < 1e-9
    checks["O/U complementary"] = abs(mk[("OU", "O", 2.5)]["prob"] + mk[("OU", "U", 2.5)]["prob"] - 1) < 1e-9
    checks["AH 0 == DNB fair odds"] = abs(mk[("AH", "H", 0.0)]["fair_odds"] - mk[("DNB", "H", 0.0)]["fair_odds"]) < 1e-9
    checks["AH -0.25 formula"] = abs(mk[("AH", "H", -0.25)]["fair_odds"] - (1 - 0.5 * pdr) / ph) < 1e-9
    checks["AH -0.5 == 1X2 home"] = abs(mk[("AH", "H", -0.5)]["fair_odds"] - 1 / ph) < 1e-9

    df, att, dfn, home, rho = simulate()
    fit = fm.fit_dixon_coles(df, half_life=None)
    order = [fit.index[f"T{i:02d}"] for i in range(len(att))]
    corr_a = np.corrcoef(att, fit.attack[order])[0, 1]
    corr_d = np.corrcoef(dfn, fit.defence[order])[0, 1]
    print(f"converged={fit.converged} home={fit.home:.3f} (true {home}) rho={fit.rho:.3f} (true {rho}) "
          f"corr_att={corr_a:.3f} corr_def={corr_d:.3f}")
    checks["optimizer converged"] = fit.converged and fm.fit_dixon_coles(df).converged
    checks["intercept recovered (±0.08)"] = abs(fit.intercept + dfn.mean()) < 0.08
    checks["home advantage recovered (±0.08)"] = abs(fit.home - home) < 0.08
    checks["rho recovered (±0.10)"] = abs(fit.rho - rho) < 0.10
    checks["attack recovered (corr>0.85)"] = corr_a > 0.85
    checks["defence recovered (corr>0.85)"] = corr_d > 0.85

    _, diffs = fm.elo_ratings(df)
    outcomes = np.select([df.home_goals < df.away_goals, df.home_goals == df.away_goals], [0, 1], 2)
    b, c1, c2 = fm.fit_elo_mapping(diffs[200:], outcomes[200:])
    p_lo, p_hi = fm.elo_probs(-100, b, c1, c2), fm.elo_probs(200, b, c1, c2)
    checks["Elo probs sum to 1"] = abs(sum(p_hi) - 1) < 1e-9
    checks["Elo monotonic"] = p_hi[0] > p_lo[0] and p_hi[2] < p_lo[2]

    for k, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
