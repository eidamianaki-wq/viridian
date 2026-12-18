"""BETIQ — Στάδιο 2Β: μοντέλο ομάδων μπάσκετ (EuroLeague/EuroCup).

  ORtg (πόντοι/100 κατοχές) = μ + h·εντός + o_επίθεσης − d_άμυνας αντιπάλου
  Pace (κατοχές/αγώνα)      = π + p_γηπεδούχου + p_φιλοξενούμενου
Ridge regression με χρονική απόσβεση. Αναμενόμενοι πόντοι = ORtg·Pace/100.
Διαφορά, σύνολο, πόντοι ομάδας ~ διακριτοποιημένη Κανονική με σ από τα κατάλοιπα.
Τα σκορ περιλαμβάνουν παράταση. Εκπαίδευση μόνο με αγώνες πριν από το as_of (χωρίς διαρροή).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm

import storage

MODEL_BB = "bb_ratings_v1"
WINDOW_DAYS = 365
HALF_LIFE_DAYS = 90
LAMBDA_RTG = 6.0
LAMBDA_PACE = 4.0
MIN_TEAM_GAMES = 6
MIN_LEAGUE_GAMES = 40
COMP_PARAMS = {"E": (10.0, 150), "U": (4.0, 365)}   # (λ, half-life) — Στάδιο 4Β


def use_params(comp):
    global LAMBDA_RTG, HALF_LIFE_DAYS
    LAMBDA_RTG, HALF_LIFE_DAYS = COMP_PARAMS.get(comp, (6.0, 90))

DDL = """
CREATE TABLE IF NOT EXISTS basket_predictions (
    game_id TEXT NOT NULL, model TEXT NOT NULL, market TEXT NOT NULL,
    selection TEXT NOT NULL, line REAL NOT NULL,
    prob REAL, prob_low REAL, prob_high REAL, fair_odds REAL, confidence TEXT,
    n_train INTEGER, data_asof TEXT, created_at TEXT, details TEXT,
    PRIMARY KEY (game_id, model, market, selection, line)
);
CREATE TABLE IF NOT EXISTS basket_prediction_skips (
    game_id TEXT NOT NULL, model TEXT NOT NULL, reason TEXT, created_at TEXT,
    PRIMARY KEY (game_id, model)
);
"""


@dataclass
class BBFit:
    teams: list
    mu: float
    home: float
    off: np.ndarray
    dfn: np.ndarray
    pace0: float
    pace: np.ndarray
    sd_margin: float
    sd_total: float
    sd_team: float
    n_games: int
    last_date: str
    games_per_team: dict
    index: dict = field(init=False)

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.teams)}

    def expected(self, home, away):
        i, j = self.index[home], self.index[away]
        pace = self.pace0 + self.pace[i] + self.pace[j]
        ph = (self.mu + self.home + self.off[i] - self.dfn[j]) * pace / 100
        pa = (self.mu + self.off[j] - self.dfn[i]) * pace / 100
        return float(ph), float(pa), float(pace)


def load_games(conn, comp, as_of, days=WINDOW_DAYS):
    start = (date.fromisoformat(as_of) - timedelta(days=days)).isoformat()
    return storage.read_sql(conn, """
        SELECT t.game_id, g.game_date, g.home_code AS home, g.away_code AS away,
               t.pts AS home_pts, t.opp_pts AS away_pts, t.pace
        FROM basket_team_games t JOIN basket_games g USING (game_id)
        WHERE t.competition=? AND t.is_home=1 AND g.played=1 AND g.game_date>=? AND g.game_date<?
        ORDER BY g.game_date""", (comp, start, as_of))


def _ridge(X, y, w, lam):
    A = X.T @ (X * w[:, None]) + np.diag(lam)
    return np.linalg.solve(A, X.T @ (w * y))


def fit_bb(games, teams=None):
    teams = teams or sorted(set(games["home"]) | set(games["away"]))
    ix = {t: i for i, t in enumerate(teams)}
    n, N = len(teams), len(games)
    hi = games["home"].map(ix).to_numpy()
    ai = games["away"].map(ix).to_numpy()
    dates = pd.to_datetime(games["game_date"])
    w = np.exp(-np.log(2) / HALF_LIFE_DAYS * (dates.max() - dates).dt.days.to_numpy())
    pace = games["pace"].to_numpy(float)
    hp = games["home_pts"].to_numpy(float)
    ap = games["away_pts"].to_numpy(float)
    r = np.arange(N)
    X = np.zeros((2 * N, 2 + 2 * n))
    X[:, 0] = 1.0
    X[:N, 1] = 1.0
    X[r, 2 + hi] = 1.0
    X[r, 2 + n + ai] = -1.0
    X[N + r, 2 + ai] = 1.0
    X[N + r, 2 + n + hi] = -1.0
    y = np.concatenate([100 * hp / pace, 100 * ap / pace])
    b = _ridge(X, y, np.r_[w, w], np.r_[1e-8, 1e-8, np.full(2 * n, LAMBDA_RTG)])
    mu, home = b[0], b[1]
    off, dfn = b[2:2 + n].copy(), b[2 + n:].copy()
    co, cd = off.mean(), dfn.mean()
    off -= co
    dfn -= cd
    mu += co - cd
    Xp = np.zeros((N, 1 + n))
    Xp[:, 0] = 1.0
    np.add.at(Xp, (r, 1 + hi), 1.0)
    np.add.at(Xp, (r, 1 + ai), 1.0)
    bp = _ridge(Xp, pace, w, np.r_[1e-8, np.full(n, LAMBDA_PACE)])
    pace0, pc = bp[0], bp[1:].copy()
    cp = pc.mean()
    pc -= cp
    pace0 += 2 * cp
    pace_hat = pace0 + pc[hi] + pc[ai]
    ph = (mu + home + off[hi] - dfn[ai]) * pace_hat / 100
    pa = (mu + off[ai] - dfn[hi]) * pace_hat / 100
    infl = N / max(N - n - 1, 1)
    sd_m = float(np.sqrt(np.mean(((hp - ap) - (ph - pa)) ** 2) * infl))
    sd_t = float(np.sqrt(np.mean(((hp + ap) - (ph + pa)) ** 2) * infl))
    sd_team = float(np.sqrt(np.mean(np.r_[hp - ph, ap - pa] ** 2) * infl))
    counts = pd.concat([games["home"], games["away"]]).value_counts().to_dict()
    return BBFit(list(teams), float(mu), float(home), off, dfn, float(pace0), pc, sd_m, sd_t, sd_team,
                 N, str(games["game_date"].max()), counts)


def line_probs(mean, sd, line):
    """P(πάνω), P(push), P(κάτω) για ακέραιο αποτέλεσμα ~ διακριτοποιημένη Κανονική."""
    if abs(line - round(line)) < 1e-9:
        over = 1 - norm.cdf(line + 0.5, mean, sd)
        under = norm.cdf(line - 0.5, mean, sd)
    else:
        over = 1 - norm.cdf(line, mean, sd)
        under = 1 - over
    return float(over), float(1 - over - under), float(under)


def _fair(win, push=0.0):
    return (1 - push) / win if win > 0 else np.inf


def game_markets(fit, home, away, lines=None):
    ph, pa, pace = fit.expected(home, away)
    mm, tm = ph - pa, ph + pa
    if lines is None:
        c, t = round(mm), round(tm)
        lines = {"HCP": [-c + k + 0.5 for k in range(-10, 10)],
                 "TOT": [t + k + 0.5 for k in range(-15, 15)],
                 "TT_H": [round(ph) + k + 0.5 for k in range(-8, 8)],
                 "TT_A": [round(pa) + k + 0.5 for k in range(-8, 8)]}
    out = []

    def add(market, sel, line, prob, fair):
        out.append(dict(market=market, selection=sel, line=float(line), prob=float(prob), fair_odds=float(fair)))

    o, pu, _ = line_probs(mm, fit.sd_margin, 0)
    p_home = o + pu / 2          # ισοπαλία κανονικού χρόνου -> παράταση 50/50
    add("ML", "H", 0, p_home, 1 / p_home)
    add("ML", "A", 0, 1 - p_home, 1 / (1 - p_home))
    for L in lines["HCP"]:       # ο γηπεδούχος καλύπτει αν διαφορά + L > 0
        o, pu, u = line_probs(mm, fit.sd_margin, -L)
        add("HCP", "H", L, o, _fair(o, pu))
        add("HCP", "A", -L, u, _fair(u, pu))
    for T in lines["TOT"]:
        o, pu, u = line_probs(tm, fit.sd_total, T)
        add("TOT", "O", T, o, _fair(o, pu))
        add("TOT", "U", T, u, _fair(u, pu))
    for key, mean in (("TT_H", ph), ("TT_A", pa)):
        for T in lines[key]:
            o, pu, u = line_probs(mean, fit.sd_team, T)
            add(key, "O", T, o, _fair(o, pu))
            add(key, "U", T, u, _fair(u, pu))
    return ph, pa, pace, out, lines


def confidence_label(width, min_n):
    """Συμβάσεις — θα βαθμονομηθούν στο Στάδιο 4."""
    if width is None or not np.isfinite(width):
        return "Μη εκτιμημένη"
    lab = "Υψηλή" if width <= 0.08 else "Μέτρια" if width <= 0.15 else "Χαμηλή"
    if min_n < 12 and lab == "Υψηλή":
        lab = "Μέτρια"
    return lab


def predict_competition(conn, comp, as_of=None, days_ahead=7, n_boot=20, seed=0):
    use_params(comp)
    as_of = as_of or date.today().isoformat()
    until = (date.fromisoformat(as_of) + timedelta(days=days_ahead)).isoformat()
    fx = storage.read_sql(conn, "SELECT game_id, home_code, away_code FROM basket_games "
                                "WHERE competition=? AND played=0 AND game_date BETWEEN ? AND ?",
                          (comp, as_of, until))
    if fx.empty:
        return 0, 0
    games = load_games(conn, comp, as_of)
    created = storage.utcnow()
    preds, skips = [], []
    fit, boots = None, []
    if len(games) >= MIN_LEAGUE_GAMES:
        fit = fit_bb(games)
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            idx = rng.integers(0, len(games), len(games))
            boots.append(fit_bb(games.iloc[idx].reset_index(drop=True), teams=fit.teams))
    for g in fx.itertuples():
        if fit is None:
            skips.append((g.game_id, MODEL_BB, f"λίγοι αγώνες στη βάση ({len(games)} < {MIN_LEAGUE_GAMES})"))
            continue
        nh, na = fit.games_per_team.get(g.home_code, 0), fit.games_per_team.get(g.away_code, 0)
        if min(nh, na) < MIN_TEAM_GAMES:
            skips.append((g.game_id, MODEL_BB, f"ανεπαρκές δείγμα: {g.home_code}={nh}, {g.away_code}={na} "
                                               f"αγώνες (ελάχ. {MIN_TEAM_GAMES})"))
            continue
        ph, pa, pace, mk, lines = game_markets(fit, g.home_code, g.away_code)
        bv = {}
        for b in boots:
            for x in game_markets(b, g.home_code, g.away_code, lines)[3]:
                bv.setdefault((x["market"], x["selection"], x["line"]), []).append(x["prob"])
        ml_vals = bv.get(("ML", "H", 0.0), [])
        width = float(np.percentile(ml_vals, 90) - np.percentile(ml_vals, 10)) if len(ml_vals) >= 5 else np.nan
        conf = confidence_label(width, min(nh, na))
        det = json.dumps({"home_pts": round(ph, 1), "away_pts": round(pa, 1), "pace": round(pace, 1),
                          "margin_mean": round(ph - pa, 2), "total_mean": round(ph + pa, 2),
                          "sd_margin": round(fit.sd_margin, 2), "sd_total": round(fit.sd_total, 2),
                          "sd_team": round(fit.sd_team, 2), "home_adv_per100": round(fit.home, 2),
                          "min_team_games": int(min(nh, na)), "n_boot": n_boot,
                          "assumption": "διακριτοποιημένη Κανονική· σκορ με παράταση· ισοπαλία -> 50/50"},
                         ensure_ascii=False)
        for x in mk:
            if x["market"] != "ML" and not 0.1 < x["prob"] < 0.9:
                continue
            vals = bv.get((x["market"], x["selection"], x["line"]), [])
            lo, hi = (float(np.percentile(vals, 10)), float(np.percentile(vals, 90))) if len(vals) >= 5 \
                else (np.nan, np.nan)
            preds.append(dict(game_id=g.game_id, model=MODEL_BB, market=x["market"], selection=x["selection"],
                              line=x["line"], prob=x["prob"], prob_low=lo, prob_high=hi, fair_odds=x["fair_odds"],
                              confidence=conf, n_train=fit.n_games, data_asof=fit.last_date,
                              created_at=created, details=det))
    ids = fx["game_id"].tolist()
    marks = ",".join("?" * len(ids))
    with conn:
        conn.execute(f"DELETE FROM basket_predictions WHERE game_id IN ({marks})", ids)
        conn.execute(f"DELETE FROM basket_prediction_skips WHERE game_id IN ({marks})", ids)
    storage.upsert(conn, "basket_predictions", pd.DataFrame(preds),
                   ["game_id", "model", "market", "selection", "line"])
    storage.upsert(conn, "basket_prediction_skips",
                   pd.DataFrame(skips, columns=["game_id", "model", "reason"]).assign(created_at=created),
                   ["game_id", "model"])
    return len(preds), len(skips)


def holdout_check(conn, comp, holdout_days=21):
    use_params(comp)
    """Εκπαίδευση χωρίς τις τελευταίες ημέρες, πρόβλεψη αυτών (χωρίς ενημέρωση ratings)."""
    allg = load_games(conn, comp, (date.today() + timedelta(days=1)).isoformat())
    if len(allg) < MIN_LEAGUE_GAMES + 10:
        return None
    cutoff = (pd.to_datetime(allg["game_date"]).max() - pd.Timedelta(days=holdout_days)).strftime("%Y-%m-%d")
    train, test = allg[allg["game_date"] < cutoff], allg[allg["game_date"] >= cutoff]
    if len(train) < MIN_LEAGUE_GAMES or test.empty:
        return None
    fit = fit_bb(train)
    rows = []
    for g in test.itertuples():
        if min(fit.games_per_team.get(g.home, 0), fit.games_per_team.get(g.away, 0)) < MIN_TEAM_GAMES:
            continue
        ph, pa, _ = fit.expected(g.home, g.away)
        o, pu, _ = line_probs(ph - pa, fit.sd_margin, 0)
        m_act = g.home_pts - g.away_pts
        rows.append(dict(em=m_act - (ph - pa), et=(g.home_pts + g.away_pts) - (ph + pa),
                         p=o + pu / 2, y=float(m_act > 0), z=(m_act - (ph - pa)) / fit.sd_margin))
    if not rows:
        return None
    r = pd.DataFrame(rows)
    base = float((train["home_pts"] > train["away_pts"]).mean())
    p = r["p"].clip(1e-6, 1 - 1e-6)
    return {"αγώνες_ελέγχου": len(r),
            "MAE_διαφοράς": round(float(r["em"].abs().mean()), 2),
            "MAE_συνόλου": round(float(r["et"].abs().mean()), 2),
            "μέσο_σφάλμα_συνόλου": round(float(r["et"].mean()), 2),
            "Brier_μοντέλου": round(float(((p - r["y"]) ** 2).mean()), 4),
            "Brier_βάσης_μόνο_έδρα": round(float(((base - r["y"]) ** 2).mean()), 4),
            "LogLoss_μοντέλου": round(float(-(r["y"] * np.log(p) + (1 - r["y"]) * np.log(1 - p)).mean()), 4),
            "κάλυψη_±1σ_(αναμ._0.68)": round(float((r["z"].abs() <= 1).mean()), 3)}


def summary(conn):
    p = storage.read_sql(conn, """SELECT p.game_id, p.market, p.selection, p.line, p.prob, p.prob_low, p.prob_high,
        p.fair_odds, p.confidence, p.details, g.game_date, g.competition, g.home_team, g.away_team
        FROM basket_predictions p JOIN basket_games g USING (game_id) WHERE p.model=?""", (MODEL_BB,))
    if p.empty:
        return "Καμία πρόβλεψη για τις επόμενες ημέρες."
    rows = []
    for _, d in p.groupby("game_id"):
        ml = d[(d["market"] == "ML") & (d["selection"] == "H")].iloc[0]
        h = d[(d["market"] == "HCP") & (d["selection"] == "H")]
        h = h.loc[(h["prob"] - 0.5).abs().idxmin()]
        t = d[(d["market"] == "TOT") & (d["selection"] == "O")]
        t = t.loc[(t["prob"] - 0.5).abs().idxmin()]
        det = json.loads(ml["details"])
        rows.append({"Ημ/νία": ml["game_date"], "Δ": ml["competition"],
                     "Αγώνας": f"{ml['home_team']} - {ml['away_team']}"[:44],
                     "Πόντοι": f"{det['home_pts']:.1f}-{det['away_pts']:.1f}",
                     "P(1)": round(ml["prob"], 3), "Διάστ.": f"{ml['prob_low']:.2f}-{ml['prob_high']:.2f}",
                     "Fair1": round(ml["fair_odds"], 2), "Handicap1": f"{h['line']:+.1f}@{h['fair_odds']:.2f}",
                     "Over": f"{t['line']}@{t['fair_odds']:.2f}", "Conf": ml["confidence"]})
    return pd.DataFrame(rows).sort_values("Ημ/νία").to_string(index=False)


def main(argv=None):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    p = argparse.ArgumentParser(description="BETIQ basketball models")
    p.add_argument("--competitions", nargs="*", default=["E", "U"])
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--boot", type=int, default=20)
    a = p.parse_args(argv)
    conn = storage.connect()
    conn.executescript(DDL)
    as_of = date.today().isoformat()
    for comp in a.competitions:
        n_p, n_s = predict_competition(conn, comp, as_of, a.days, a.boot)
        print(f"\n[{comp}] γραμμές αγορών={n_p}, αγώνες χωρίς πρόβλεψη={n_s}")
        print(f"[{comp}] έλεγχος εκτός δείγματος (τελευταίες 21 ημέρες): {holdout_check(conn, comp)}")
    print("\n=== ΠΡΟΒΛΕΨΕΙΣ ΑΓΩΝΩΝ (επόμενες ημέρες) ===")
    print(summary(conn))
    sk = storage.read_sql(conn, "SELECT g.home_team, g.away_team, s.reason FROM basket_prediction_skips s "
                                "JOIN basket_games g USING (game_id)")
    if not sk.empty:
        print("\nΧωρίς πρόβλεψη:\n" + sk.to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
