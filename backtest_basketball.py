"""BETIQ — Στάδιο 4Α: walk-forward backtest μπάσκετ (ομάδες + props).

Κάθε εβδομάδα: εκπαίδευση ΜΟΝΟ με δεδομένα πριν από την αποκοπή, πρόβλεψη των επόμενων 7 ημερών.
Δεν υπάρχουν δωρεάν ιστορικές αποδόσεις μπάσκετ: μετριέται ακρίβεια/βαθμονόμηση, ΟΧΙ ROI/CLV.
Props: αξιολόγηση σε ΟΛΕΣ τις συμμετοχές (λεπτά > 0), όπως κρίνονται τα στοιχήματα.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

import basketball_models as bm
import player_props as pp
import storage

PROP_STATS = ["PTS", "REB", "AST", "PRA", "3PM"]
VARIANTS = {
    "τρέχον(>=5')":    dict(min_play=5.0, opp=True, pace=True, mean="model"),
    "όλες_συμμετοχές": dict(min_play=0.01, opp=True, pace=True, mean="model"),
    "χωρίς_αντίπαλο":  dict(min_play=0.01, opp=False, pace=True, mean="model"),
    "χωρίς_pace":      dict(min_play=0.01, opp=True, pace=False, mean="model"),
    "ΜΟ_σεζόν":        dict(min_play=0.01, opp=True, pace=True, mean="avg"),
    "ΜΟ_τελ10":        dict(min_play=0.01, opp=True, pace=True, mean="l10"),
}


def _cutoffs(dates, warmup_days=28):
    d = pd.to_datetime(pd.Series(dates))
    start = d.min() + pd.Timedelta(days=warmup_days)
    start = start - pd.Timedelta(days=start.weekday())
    return [x.strftime("%Y-%m-%d") for x in pd.date_range(start, d.max() + pd.Timedelta(days=1), freq="7D")]


def _team_metrics(d):
    p = d["p"].clip(1e-6, 1 - 1e-6)
    return pd.Series({
        "αγώνες": len(d),
        "Brier": ((p - d["y"]) ** 2).mean(),
        "Brier_βάσης": ((d["base"] - d["y"]) ** 2).mean(),
        "LogLoss": -(d["y"] * np.log(p) + (1 - d["y"]) * np.log(1 - p)).mean(),
        "MAE_διαφοράς": d["em"].abs().mean(),
        "MAE_συνόλου": d["et"].abs().mean(),
        "μέσο_σφάλμα_συνόλου": d["et"].mean(),
        "κάλυψη±1σ_διαφ(0.68)": (d["zm"].abs() <= 1).mean(),
        "κάλυψη±1σ_συνόλου(0.68)": (d["zt"].abs() <= 1).mean(),
    })


def backtest_teams(conn, comp):
    allg = bm.load_games(conn, comp, (date.today() + timedelta(days=1)).isoformat(), days=3650)
    if allg.empty:
        return None, None
    season_of = storage.read_sql(conn, "SELECT game_id, season FROM basket_games WHERE competition=?",
                                 (comp,)).set_index("game_id")["season"]
    rows = []
    for c in _cutoffs(allg["game_date"]):
        end = (date.fromisoformat(c) + timedelta(days=7)).isoformat()
        test = allg[(allg["game_date"] >= c) & (allg["game_date"] < end)]
        if test.empty:
            continue
        train = bm.load_games(conn, comp, c)
        if len(train) < bm.MIN_LEAGUE_GAMES:
            continue
        fit = bm.fit_bb(train)
        base = float((train["home_pts"] > train["away_pts"]).mean())
        for g in test.itertuples():
            if min(fit.games_per_team.get(g.home, 0), fit.games_per_team.get(g.away, 0)) < bm.MIN_TEAM_GAMES:
                continue
            ph, pa, _ = fit.expected(g.home, g.away)
            o, pu, _ = bm.line_probs(ph - pa, fit.sd_margin, 0)
            m, t = g.home_pts - g.away_pts, g.home_pts + g.away_pts
            rows.append(dict(season=season_of.get(g.game_id), p=o + pu / 2, base=base, y=float(m > 0),
                             zm=(m - (ph - pa)) / fit.sd_margin, zt=(t - (ph + pa)) / fit.sd_total,
                             em=m - (ph - pa), et=t - (ph + pa)))
    r = pd.DataFrame(rows)
    if r.empty:
        return None, None
    summ = pd.DataFrame({f"σεζόν {s}": _team_metrics(d) for s, d in r.groupby("season")}).T
    summ.loc["ΟΛΑ"] = _team_metrics(r)
    r["κλάση"] = pd.cut(r["p"], [0, .2, .35, .5, .65, .8, 1.0])
    calib = r.groupby("κλάση", observed=True).agg(αγώνες=("y", "size"), μέση_πρόβλεψη=("p", "mean"),
                                                  πραγματικό=("y", "mean"))
    return summ.round(4), calib.round(3)


def backtest_props(conn, comp):
    box_all = pp.load_box(conn, comp, (date.today() + timedelta(days=1)).isoformat(), days=3650)
    if box_all.empty:
        return None
    rows = []
    orig = pp.MIN_PLAY_MIN
    try:
        for c in _cutoffs(box_all["game_date"]):
            end = (date.fromisoformat(c) + timedelta(days=7)).isoformat()
            test = box_all[(box_all["game_date"] >= c) & (box_all["game_date"] < end) & (box_all["minutes"] > 0)]
            start = (date.fromisoformat(c) - timedelta(days=pp.WINDOW_DAYS)).isoformat()
            train = box_all[(box_all["game_date"] < c) & (box_all["game_date"] >= start)]
            if test.empty or train.empty:
                continue
            games = bm.load_games(conn, comp, c)
            fit = bm.fit_bb(games) if len(games) >= bm.MIN_LEAGUE_GAMES else None
            by_player = {pid: d for pid, d in train.groupby("player_id")}
            ctxs = {}
            for mp in {v["min_play"] for v in VARIANTS.values()}:
                pp.MIN_PLAY_MIN = mp
                ctxs[mp] = pp.league_context(train)
            for t in test.itertuples():
                pr = by_player.get(t.player_id)
                if pr is None:
                    continue
                home, away = (t.team_code, t.opp_code) if t.is_home == 1 else (t.opp_code, t.team_code)
                pace = fit.expected(home, away)[2] if (fit and home in fit.index and away in fit.index) else None
                projs = {}
                for name, v in VARIANTS.items():
                    pp.MIN_PLAY_MIN = v["min_play"]
                    ctx = ctxs[v["min_play"]] if v["opp"] else {**ctxs[v["min_play"]], "opp": {}}
                    proj, _ = pp.project_player(pr, ctx, t.opp_code, pace if v["pace"] else None, [])
                    if proj is None:
                        break
                    projs[name] = proj
                if len(projs) < len(VARIANTS):
                    continue
                for s in PROP_STATS:
                    actual = float(sum(getattr(t, x) for x in pp.STATS[s]))
                    L = np.floor(projs["ΜΟ_σεζόν"]["stats"][s]["avg"]) + 0.5
                    for name, v in VARIANTS.items():
                        st = projs[name]["stats"][s]
                        mean = st["mean"] if v["mean"] == "model" else st[v["mean"]]
                        d = pp._dist(max(mean, 1e-6), st["ratio"])
                        p_over = float(1 - d.cdf(np.floor(L)))
                        over = float(actual > L)
                        rows.append((s, name, actual - mean, p_over, over, (p_over - over) ** 2,
                                     float(actual <= d.ppf(0.8))))
    finally:
        pp.MIN_PLAY_MIN = orig
    r = pd.DataFrame(rows, columns=["stat", "εκδοχή", "err", "p_over", "over", "bs", "in80"])
    if r.empty:
        return None
    r["εκδοχή"] = pd.Categorical(r["εκδοχή"], categories=list(VARIANTS), ordered=True)
    return r.groupby(["stat", "εκδοχή"], observed=True).agg(
        δείγμα=("err", "size"), MAE=("err", lambda e: e.abs().mean()), μέσο_σφάλμα=("err", "mean"),
        Brier_γραμμής=("bs", "mean"), μέση_P_over=("p_over", "mean"), πραγματικό_over=("over", "mean"),
        κάλυψη_80=("in80", "mean")).round(3)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    conn = storage.connect()
    for comp, name in (("E", "EuroLeague"), ("U", "EuroCup")):
        print(f"\n==================== {name} ====================")
        summ, calib = backtest_teams(conn, comp)
        if summ is not None:
            print("Μοντέλο ομάδων (walk-forward):\n" + summ.to_string())
            print("\nΒαθμονόμηση P(νίκη γηπεδούχου):\n" + calib.to_string())
        props = backtest_props(conn, comp)
        if props is not None:
            print("\nPlayer props (walk-forward, όλες οι συμμετοχές):\n" + props.to_string())
    conn.close()


if __name__ == "__main__":
    main()
