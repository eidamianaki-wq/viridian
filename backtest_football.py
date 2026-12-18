"""BETIQ — Στάδιο 4Γ: walk-forward backtest ποδοσφαίρου απέναντι στην αγορά.

Κάθε εβδομάδα: Dixon-Coles και Elo εκπαιδεύονται ΜΟΝΟ με αγώνες πριν από την αποκοπή.
Σύγκριση με Pinnacle closing (χωρίς γκανιότα). Υποθετικά flat στοιχήματα στις μέσες
pre-closing αποδόσεις της αγοράς όταν EV > κατώφλι · CLV έναντι Pinnacle closing.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

import config
import football_models as fm
import storage

LEAGUES = ["E0", "D1", "SP1", "I1", "F1", "G1"]
TEST_FROM = "2024-08-01"
EV_THRESHOLDS = [0.0, 0.03, 0.05, 0.10]


def load(conn, comp):
    return storage.read_sql(conn, """
        SELECT m.match_id, m.season, m.match_date, m.home_team, m.away_team,
               m.home_goals, m.away_goals, m.ht_home_goals, m.ht_away_goals,
               o.psc_h, o.psc_d, o.psc_a, o.psc_o25, o.psc_u25,
               o.avg_h, o.avg_d, o.avg_a, o.avg_o25, o.avg_u25
        FROM football_matches m LEFT JOIN football_odds_hist o USING (match_id)
        WHERE m.competition_code=? AND m.status='played' ORDER BY m.match_date""", (comp,))


def _novig(*odds):
    q = np.array([1 / o if (o is not None and np.isfinite(o) and o > 1) else np.nan for o in odds], float)
    return q / q.sum()


def walk(comp, df):
    d0 = pd.Timestamp(TEST_FROM)
    d0 = d0 - pd.Timedelta(days=d0.weekday())
    last = pd.to_datetime(df["match_date"]).max() + pd.Timedelta(days=1)
    rows, prev = [], None
    for c in [x.strftime("%Y-%m-%d") for x in pd.date_range(d0, last, freq="7D")]:
        end = (date.fromisoformat(c) + timedelta(days=7)).isoformat()
        test = df[(df["match_date"] >= c) & (df["match_date"] < end)]
        if test.empty:
            continue
        start = (date.fromisoformat(c) - timedelta(days=fm.TRAIN_DAYS)).isoformat()
        train = df[(df["match_date"] >= start) & (df["match_date"] < c)]
        if len(train) < fm.MIN_LEAGUE_MATCHES:
            continue
        teams = sorted(set(train["home_team"]) | set(train["away_team"]))
        init = prev.params if (prev is not None and prev.teams == teams) else None
        fit = fm.fit_dixon_coles(train, teams=teams, init=init)
        prev = fit
        counts = pd.concat([train["home_team"], train["away_team"]]).value_counts()
        hist = df[df["match_date"] < c]
        elo_r, emap = None, None
        if len(hist) >= 2 * fm.MIN_LEAGUE_MATCHES:
            elo_r, diffs = fm.elo_ratings(hist)
            outc = np.select([hist["home_goals"] < hist["away_goals"],
                              hist["home_goals"] == hist["away_goals"]], [0, 1], 2)
            b = len(hist) // 4
            emap = fm.fit_elo_mapping(diffs[b:], outc[b:])
        for g in test.itertuples():
            if min(counts.get(g.home_team, 0), counts.get(g.away_team, 0)) < config.MIN_TEAM_MATCHES:
                continue
            lam, mu = fit.rates(g.home_team, g.away_team)
            m = fm.score_matrix(lam, mu, fit.rho)
            gg = np.arange(m.shape[0])
            H, A = np.meshgrid(gg, gg, indexing="ij")
            ph, pdr, pa = m[H > A].sum(), m[H == A].sum(), m[H < A].sum()
            po = m[H + A > 2.5].sum()
            eh = ed = ea = np.nan
            if emap and g.home_team in elo_r and g.away_team in elo_r:
                eh, ed, ea = fm.elo_probs(elo_r[g.home_team] + fm.ELO_HOME - elo_r[g.away_team], *emap)
            mk = _novig(g.psc_h, g.psc_d, g.psc_a)
            mko = _novig(g.psc_o25, g.psc_u25)
            hg, ag = g.home_goals, g.away_goals
            rows.append(dict(comp=comp, season=g.season, y=0 if hg > ag else 1 if hg == ag else 2,
                             over=float(hg + ag > 2.5), dc_H=ph, dc_D=pdr, dc_A=pa, dc_o=po,
                             elo_H=eh, elo_D=ed, elo_A=ea, mk_H=mk[0], mk_D=mk[1], mk_A=mk[2],
                             mk_o=mko[0], mk_u=mko[1], avg_H=g.avg_h, avg_D=g.avg_d, avg_A=g.avg_a,
                             avg_o=g.avg_o25, avg_u=g.avg_u25))
    return rows


def _ll3(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())


def _br3(P, y):
    return float(((P - np.eye(3)[y]) ** 2).sum(1).mean())


def _ll2(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def accuracy(r):
    s = r.dropna(subset=["mk_H", "elo_H", "dc_H"])
    y = s["y"].to_numpy().astype(int)
    P = {k: s[[f"{k}_H", f"{k}_D", f"{k}_A"]].to_numpy(float) for k in ("dc", "elo", "mk")}
    out = {"αγώνες_1X2": len(s),
           "LL_DixonColes": _ll3(P["dc"], y), "LL_Elo": _ll3(P["elo"], y), "LL_Pinnacle": _ll3(P["mk"], y),
           "LL_μείξη_50/50": _ll3(0.5 * P["dc"] + 0.5 * P["mk"], y),
           "Brier_DC": _br3(P["dc"], y), "Brier_Pinnacle": _br3(P["mk"], y)}
    o = r.dropna(subset=["mk_o", "dc_o"])
    out.update({"αγώνες_OU": len(o), "LL_OU_DC": _ll2(o["dc_o"].to_numpy(), o["over"].to_numpy()),
                "LL_OU_Pinnacle": _ll2(o["mk_o"].to_numpy(), o["over"].to_numpy())})
    return out


def betting(r):
    sel = []
    for k, s in enumerate("HDA"):
        sel.append(pd.DataFrame({"αγορά": "1X2", "p": r[f"dc_{s}"], "odds": r[f"avg_{s}"],
                                 "win": (r["y"] == k).astype(float), "close": 1 / r[f"mk_{s}"]}))
    sel.append(pd.DataFrame({"αγορά": "OU2.5", "p": r["dc_o"], "odds": r["avg_o"],
                             "win": r["over"], "close": 1 / r["mk_o"]}))
    sel.append(pd.DataFrame({"αγορά": "OU2.5", "p": 1 - r["dc_o"], "odds": r["avg_u"],
                             "win": 1 - r["over"], "close": 1 / r["mk_u"]}))
    S = pd.concat(sel, ignore_index=True)
    S = S.apply(pd.to_numeric, errors="ignore").dropna()
    S = S[(S["odds"] > 1) & np.isfinite(S["close"])]
    S["ev"] = S["p"] * S["odds"] - 1
    S["profit"] = np.where(S["win"] == 1, S["odds"] - 1, -1.0)
    S["clv"] = S["odds"] / S["close"] - 1
    rows = []
    for thr in EV_THRESHOLDS:
        for mkt, d in S[S["ev"] > thr].groupby("αγορά"):
            n = len(d)
            roi = d["profit"].mean()
            se = d["profit"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append({"αγορά": mkt, "EV_μοντέλου_>": thr, "στοιχήματα": n, "ROI": roi,
                         "z_ROI": roi / se if se else np.nan, "μέσο_CLV": d["clv"].mean(),
                         "%_θετικό_CLV": (d["clv"] > 0).mean(), "μέση_απόδοση": d["odds"].mean()})
    all_ = S.groupby("αγορά").agg(στοιχήματα=("profit", "size"), ROI=("profit", "mean"), μέσο_CLV=("clv", "mean"))
    return pd.DataFrame(rows).round(4), all_.round(4)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    conn = storage.connect()
    rows = []
    for comp in LEAGUES:
        df = load(conn, comp)
        if df.empty:
            print(f"{comp}: χωρίς δεδομένα")
            continue
        rr = walk(comp, df)
        print(f"{comp}: {len(rr)} αγώνες στο backtest", flush=True)
        rows += rr
    r = pd.DataFrame(rows)
    if r.empty:
        print("Κανένα αποτέλεσμα.")
        return
    acc = pd.DataFrame({c: accuracy(d) for c, d in r.groupby("comp")}).T
    acc.loc["ΟΛΑ"] = accuracy(r)
    print("\n=== Ακρίβεια πιθανοτήτων (LogLoss/Brier: μικρότερο = καλύτερο) ===")
    print(acc.round(4).to_string())
    bt, base = betting(r)
    print("\n=== Υποθετικά flat στοιχήματα στις μέσες pre-closing αποδόσεις (όλα τα πρωταθλήματα) ===")
    print("(z_ROI: |z|<2 σημαίνει ότι το αποτέλεσμα δεν ξεχωρίζει από την τύχη)")
    print(bt.to_string(index=False))
    print("\nΑναφορά — ΟΛΕΣ οι επιλογές χωρίς φίλτρο (≈ κόστος γκανιότας):")
    print(base.to_string())
    by_season = r.groupby("season").size()
    print("\nΑγώνες ανά σεζόν:", by_season.to_dict())
    conn.close()


if __name__ == "__main__":
    main()
