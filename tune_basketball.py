"""BETIQ — Στάδιο 4Β: ρύθμιση παραμέτρων μπάσκετ ΧΩΡΙΣ διαρροή.
Επιλογή μόνο με τη σεζόν 2025-26 · έλεγχος στη σεζόν 2026-27 (δεν χρησιμοποιείται στην επιλογή).
Props: απλοποιημένο μοντέλο (όλες οι συμμετοχές, χωρίς προσαρμογή αντιπάλου/pace).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

import basketball_models as bm
import player_props as pp
import storage
from backtest_basketball import _cutoffs

TUNE_SEASON, TEST_SEASON = 2025, 2026
LAMBDAS = [1.0, 2.0, 4.0, 6.0, 10.0, 16.0]
HALF_LIVES = [45, 90, 150, 365]
DISP_SCALES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
PROP_STATS = ["PTS", "REB", "AST", "PRA", "3PM"]
DEFAULT = (6.0, 90)


def team_preds(conn, comp, lam, hl):
    bm.LAMBDA_RTG, bm.HALF_LIFE_DAYS = lam, hl
    allg = bm.load_games(conn, comp, (date.today() + timedelta(days=1)).isoformat(), days=3650)
    season_of = storage.read_sql(conn, "SELECT game_id, season FROM basket_games WHERE competition=?",
                                 (comp,)).set_index("game_id")["season"]
    rows = []
    for c in _cutoffs(allg["game_date"]):
        end = (date.fromisoformat(c) + timedelta(days=7)).isoformat()
        start = (date.fromisoformat(c) - timedelta(days=bm.WINDOW_DAYS)).isoformat()
        test = allg[(allg["game_date"] >= c) & (allg["game_date"] < end)]
        train = allg[(allg["game_date"] >= start) & (allg["game_date"] < c)]
        if test.empty or len(train) < bm.MIN_LEAGUE_GAMES:
            continue
        fit = bm.fit_bb(train)
        for g in test.itertuples():
            if min(fit.games_per_team.get(g.home, 0), fit.games_per_team.get(g.away, 0)) < bm.MIN_TEAM_GAMES:
                continue
            ph, pa, _ = fit.expected(g.home, g.away)
            o, pu, _ = bm.line_probs(ph - pa, fit.sd_margin, 0)
            m = g.home_pts - g.away_pts
            rows.append(dict(season=season_of.get(g.game_id), p=o + pu / 2, y=float(m > 0),
                             zm=(m - (ph - pa)) / fit.sd_margin))
    return pd.DataFrame(rows)


def _team_scores(d):
    p = d["p"].clip(1e-6, 1 - 1e-6)
    return dict(αγώνες=len(d), LogLoss=float(-(d["y"] * np.log(p) + (1 - d["y"]) * np.log(1 - p)).mean()),
                Brier=float(((p - d["y"]) ** 2).mean()), κάλυψη_1σ=float((d["zm"].abs() <= 1).mean()))


def tune_teams(conn, comp):
    res = []
    for lam in LAMBDAS:
        for hl in HALF_LIVES:
            r = team_preds(conn, comp, lam, hl)
            for s, d in r.groupby("season"):
                res.append(dict(λ=lam, half_life=hl, season=s, **_team_scores(d)))
    bm.LAMBDA_RTG, bm.HALF_LIFE_DAYS = DEFAULT
    res = pd.DataFrame(res)
    tune = res[res["season"] == TUNE_SEASON].sort_values("LogLoss")
    best = tune.iloc[0]
    test = res[res["season"] == TEST_SEASON].set_index(["λ", "half_life"])
    cmp = pd.DataFrame({"τρέχουσα (λ=6, hl=90)": test.loc[DEFAULT],
                        f"επιλεγμένη (λ={best['λ']:g}, hl={best['half_life']:g})":
                            test.loc[(best["λ"], best["half_life"])]}).T
    return tune.head(5).round(4), cmp.drop(columns=["season"]).round(4)


def prop_preds(conn):
    out = []
    orig = pp.MIN_PLAY_MIN
    pp.MIN_PLAY_MIN = 0.01
    try:
        for comp in ("E", "U"):
            box_all = pp.load_box(conn, comp, (date.today() + timedelta(days=1)).isoformat(), days=3650)
            season_of = storage.read_sql(conn, "SELECT game_id, season FROM basket_games WHERE competition=?",
                                         (comp,)).set_index("game_id")["season"]
            for c in _cutoffs(box_all["game_date"]):
                end = (date.fromisoformat(c) + timedelta(days=7)).isoformat()
                start = (date.fromisoformat(c) - timedelta(days=pp.WINDOW_DAYS)).isoformat()
                test = box_all[(box_all["game_date"] >= c) & (box_all["game_date"] < end) & (box_all["minutes"] > 0)]
                train = box_all[(box_all["game_date"] < c) & (box_all["game_date"] >= start)]
                if test.empty or train.empty:
                    continue
                ctx = {**pp.league_context(train), "opp": {}}
                by_player = {pid: d for pid, d in train.groupby("player_id")}
                for t in test.itertuples():
                    pr = by_player.get(t.player_id)
                    if pr is None:
                        continue
                    proj, _ = pp.project_player(pr, ctx, t.opp_code, None, [])
                    if proj is None:
                        continue
                    for s in PROP_STATS:
                        st = proj["stats"][s]
                        out.append((season_of.get(t.game_id), s, st["mean"], st["ratio"],
                                    float(sum(getattr(t, x) for x in pp.STATS[s])), np.floor(st["avg"]) + 0.5))
    finally:
        pp.MIN_PLAY_MIN = orig
    return pd.DataFrame(out, columns=["season", "stat", "mean", "ratio", "actual", "line"])


def _prop_scores(d, c):
    m = np.maximum(d["mean"].to_numpy(), 1e-6)
    r = 1 + c * (np.maximum(d["ratio"].to_numpy(), 1.0) - 1)
    x, L = d["actual"].to_numpy(), d["line"].to_numpy()
    pois = r <= 1.0001
    rr = np.where(pois, 2.0, r)
    n, p = m / (rr - 1), 1 / rr
    logp = np.where(pois, poisson.logpmf(x, m), nbinom.logpmf(x, n, p))
    cdf_l = np.where(pois, poisson.cdf(np.floor(L), m), nbinom.cdf(np.floor(L), n, p))
    q80 = np.where(pois, poisson.ppf(0.8, m), nbinom.ppf(0.8, n, p))
    p_over, over = 1 - cdf_l, (x > L).astype(float)
    return dict(log_score=float(-logp.mean()), Brier_γραμμής=float(((p_over - over) ** 2).mean()),
                μέση_P_over=float(p_over.mean()), πραγματικό_over=float(over.mean()),
                κάλυψη_80=float((x <= q80).mean()))


def tune_props(df):
    rows = []
    for s, d in df.groupby("stat"):
        tune, test = d[d["season"] == TUNE_SEASON], d[d["season"] == TEST_SEASON]
        best_c = min(DISP_SCALES, key=lambda c: _prop_scores(tune, c)["log_score"])
        for label, c in (("τρέχουσα (c=1.0)", 1.0), (f"επιλεγμένη (c={best_c})", best_c)):
            rows.append(dict(stat=s, ρύθμιση=label, δείγμα_ελέγχου=len(test), **_prop_scores(test, c)))
    return pd.DataFrame(rows).set_index(["stat", "ρύθμιση"]).round(4)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    conn = storage.connect()
    for comp, name in (("E", "EuroLeague"), ("U", "EuroCup")):
        print(f"\n==================== {name}: μοντέλο ομάδων ====================")
        top, cmp = tune_teams(conn, comp)
        print("Καλύτερες ρυθμίσεις στη σεζόν ΡΥΘΜΙΣΗΣ 2025-26:\n" + top.to_string(index=False))
        print("\nΣύγκριση στη σεζόν ΕΛΕΓΧΟΥ 2026-27 (ανεξάρτητη):\n" + cmp.to_string())
    print("\n==================== Player props: πλάτος κατανομής ====================")
    print("(επιλογή στη 2025-26, έλεγχος στη 2026-27 · μικρότερο log_score/Brier = καλύτερο · κάλυψη_80 στόχος 0.80)")
    print(tune_props(prop_preds(conn)).to_string())
    conn.close()


if __name__ == "__main__":
    main()
