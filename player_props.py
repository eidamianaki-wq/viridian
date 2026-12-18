"""BETIQ — Στάδιο 2Β: player props μπάσκετ.

Μέσος όρος = ρυθμός/λεπτό (συρρικνωμένος προς τη λίγκα) × προβλεπόμενα λεπτά
             × προσαρμογή pace × προσαρμογή αντιπάλου (ανά στατιστικό, συρρικνωμένη).
Κατανομή: Αρνητική Διωνυμική με δείκτη διασποράς (var/mean) του παίκτη, συρρικνωμένο
προς τη λίγκα. Poisson όταν δεν υπάρχει υπερδιασπορά. ΟΧΙ κανονική κατανομή.
Διαθεσιμότητα: ΔΕΝ είναι γνωστή — μόνο ενδείξεις από απουσίες/DNP στα box scores.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

import basketball_models as bm
import storage

COMPONENTS = ["pts", "reb", "ast", "fg3m", "stl", "blk"]
STATS = {"PTS": ["pts"], "REB": ["reb"], "AST": ["ast"], "PR": ["pts", "reb"], "PA": ["pts", "ast"],
         "RA": ["reb", "ast"], "PRA": ["pts", "reb", "ast"], "3PM": ["fg3m"], "STL": ["stl"], "BLK": ["blk"]}
PRIOR_MINUTES = 60
PRIOR_GAMES_DISP = 10
OPP_PRIOR_GAMES = 10
MIN_GAMES = 5
MIN_PLAY_MIN = 0.01   # όλες οι συμμετοχές (Στάδιο 4Α)
WINDOW_DAYS = 200

DDL = """
CREATE TABLE IF NOT EXISTS basket_prop_predictions (
    game_id TEXT NOT NULL, player_id TEXT NOT NULL, player_name TEXT, team_code TEXT, opp_code TEXT,
    stat TEXT NOT NULL, line REAL NOT NULL, p_over REAL, p_under REAL, fair_over REAL, fair_under REAL,
    proj_mean REAL, confidence TEXT, n_games INTEGER, details TEXT, created_at TEXT,
    PRIMARY KEY (game_id, player_id, stat, line)
);
CREATE TABLE IF NOT EXISTS basket_prop_skips (
    game_id TEXT NOT NULL, player_id TEXT NOT NULL, player_name TEXT, reason TEXT, created_at TEXT,
    PRIMARY KEY (game_id, player_id)
);
"""


def load_box(conn, comp, as_of, days=WINDOW_DAYS):
    start = (date.fromisoformat(as_of) - timedelta(days=days)).isoformat()
    df = storage.read_sql(conn, """
        SELECT b.game_id, b.player_id, b.player_name, b.is_home, b.is_starter, b.minutes,
               b.pts, b.reb, b.ast, b.fg3m, b.stl, b.blk, g.game_date, t.pace,
               CASE WHEN b.is_home=1 THEN g.home_code ELSE g.away_code END AS team_code,
               CASE WHEN b.is_home=1 THEN g.away_code ELSE g.home_code END AS opp_code
        FROM basket_player_box b JOIN basket_games g USING (game_id)
        JOIN basket_team_games t ON t.game_id = b.game_id AND t.team_code = b.team_code
        WHERE b.competition=? AND g.game_date>=? AND g.game_date<?""", (comp, start, as_of))
    for c in COMPONENTS + ["minutes"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def league_context(box):
    played = box[box["minutes"] >= MIN_PLAY_MIN]
    tot_min = played["minutes"].sum()
    rate = {c: float(played[c].sum() / tot_min) for c in COMPONENTS}
    disp = {}
    for s, comps in STATS.items():
        v = played.assign(_v=played[comps].sum(axis=1)).groupby("player_id")["_v"].agg(["mean", "var", "count"])
        v = v[(v["count"] >= 10) & (v["mean"] > 0.3)]
        disp[s] = float(np.clip((v["var"] / v["mean"]).median(), 1.0, 10.0)) if len(v) else 1.5
    tg = box.groupby(["game_id", "team_code", "opp_code"], as_index=False).agg(
        pace=("pace", "first"), **{c: (c, "sum") for c in COMPONENTS})
    lg100 = {c: 100 * tg[c].sum() / tg["pace"].sum() for c in COMPONENTS}
    allowed = tg.groupby("opp_code").agg(n=("game_id", "count"), pace=("pace", "sum"),
                                         **{c: (c, "sum") for c in COMPONENTS})
    opp = {}
    for code, r in allowed.iterrows():
        f = {}
        for c in COMPONENTS:
            raw = (100 * r[c] / r["pace"] / lg100[c]) if lg100[c] > 0 else 1.0
            f[c] = float(np.clip((r["n"] * raw + OPP_PRIOR_GAMES) / (r["n"] + OPP_PRIOR_GAMES), 0.85, 1.15))
        opp[code] = f
    team_pace = tg.groupby("team_code")["pace"].mean().to_dict()
    return dict(rate=rate, disp=disp, opp=opp, team_pace=team_pace)


def _dist(mean, ratio):
    if ratio <= 1.0001:
        return poisson(mean)
    return nbinom(mean / (ratio - 1), 1 / ratio)


def dist_probs(mean, ratio, line):
    if mean <= 0:
        return 0.0, 0.0, 1.0
    d = _dist(mean, ratio)
    if abs(line - round(line)) < 1e-9:
        L = int(round(line))
        push = float(d.pmf(L))
        under = float(d.cdf(L - 1))
        return 1 - push - under, push, under
    under = float(d.cdf(np.floor(line)))
    return 1 - under, 0.0, under


def project_player(pr, ctx, opp, game_pace, team_recent_ids):
    pr = pr.sort_values("game_date")
    played = pr[pr["minutes"] >= MIN_PLAY_MIN]
    n = len(played)
    if n < MIN_GAMES:
        return None, f"λίγοι αγώνες με ≥{MIN_PLAY_MIN:.0f} λεπτά ({n} < {MIN_GAMES})"
    appeared = set(pr.loc[pr["minutes"] > 0, "game_id"])
    recent = list(team_recent_ids[:2])
    missed = [g for g in recent if g not in appeared]
    if len(recent) == 2 and len(missed) == 2:
        return None, "δεν αγωνίστηκε στους 2 τελευταίους αγώνες της ομάδας — άγνωστη διαθεσιμότητα"
    flags = []
    if recent and recent[0] in missed:
        flags.append("δεν αγωνίστηκε στον τελευταίο αγώνα της ομάδας")
    mins = played["minutes"].to_numpy()[::-1]
    k = min(10, len(mins))
    wts = 0.85 ** np.arange(k)
    proj_min = float((mins[:k] * wts).sum() / wts.sum())
    season_min = float(played["minutes"].mean())
    l5_min = float(played["minutes"].tail(5).mean())
    min_cv = float(played["minutes"].std(ddof=1) / season_min) if season_min > 0 else float("nan")
    if abs(l5_min - season_min) > 0.2 * season_min:
        flags.append(f"μεταβολή ρόλου: {l5_min:.1f}' τελ.5 έναντι {season_min:.1f}' σεζόν")
    team = pr["team_code"].iloc[-1]
    pace_adj = float(np.clip(game_pace / ctx["team_pace"].get(team, game_pace), 0.9, 1.1)) if game_pace else 1.0
    tot_min = played["minutes"].sum()
    comp_mean = {}
    for c in COMPONENTS:
        rate = (played[c].sum() + PRIOR_MINUTES * ctx["rate"][c]) / (tot_min + PRIOR_MINUTES)
        comp_mean[c] = rate * proj_min * pace_adj * ctx["opp"].get(opp, {}).get(c, 1.0)
    stats = {}
    for s, comps in STATS.items():
        series = played[comps].sum(axis=1)
        avg = float(series.mean())
        sd = float(series.std(ddof=1))
        r_p = (sd ** 2 / avg) if avg > 0 else ctx["disp"][s]
        ratio = max((n * r_p + PRIOR_GAMES_DISP * ctx["disp"][s]) / (n + PRIOR_GAMES_DISP), 1.0)
        stats[s] = dict(mean=float(sum(comp_mean[c] for c in comps)), ratio=float(ratio), avg=avg,
                        l5=float(series.tail(5).mean()), l10=float(series.tail(10).mean()),
                        median=float(series.median()), std=sd, cv=(sd / avg if avg > 0 else float("nan")))
    starter = pd.to_numeric(played["is_starter"], errors="coerce").tail(5).mean()
    return dict(team=team, n=n, proj_min=proj_min, season_min=season_min, min_cv=min_cv,
                starter_share=float(starter) if pd.notna(starter) else None, pace_adj=pace_adj,
                flags=flags, stats=stats), None


def predict_props(conn, comp, as_of=None, days_ahead=7):
    as_of = as_of or date.today().isoformat()
    until = (date.fromisoformat(as_of) + timedelta(days=days_ahead)).isoformat()
    fx = storage.read_sql(conn, "SELECT game_id, home_code, away_code FROM basket_games "
                                "WHERE competition=? AND played=0 AND game_date BETWEEN ? AND ?",
                          (comp, as_of, until))
    box = load_box(conn, comp, as_of)
    if fx.empty or box.empty:
        return 0, 0
    ctx = league_context(box)
    games = bm.load_games(conn, comp, as_of)
    fit = bm.fit_bb(games) if len(games) >= bm.MIN_LEAGUE_GAMES else None
    team_games = box.drop_duplicates(["game_id", "team_code"]).sort_values("game_date", ascending=False)
    avg_min = box[box["minutes"] > 0].groupby(["team_code", "player_id"])["minutes"].mean()
    created = storage.utcnow()
    preds, skips = [], []
    for g in fx.itertuples():
        pace = fit.expected(g.home_code, g.away_code)[2] if (
            fit and g.home_code in fit.index and g.away_code in fit.index) else None
        for team, opp in ((g.home_code, g.away_code), (g.away_code, g.home_code)):
            recent_ids = team_games.loc[team_games["team_code"] == team, "game_id"].tolist()
            if not recent_ids:
                continue
            roster = box[(box["team_code"] == team) & box["game_id"].isin(set(recent_ids[:5]))
                         & (box["minutes"] > 0)].drop_duplicates("player_id")[["player_id", "player_name"]]
            regs = avg_min.loc[team] if team in avg_min.index.get_level_values(0) else pd.Series(dtype=float)
            last_played = set(box[(box["game_id"] == recent_ids[0]) & (box["team_code"] == team)
                                  & (box["minutes"] > 0)]["player_id"])
            absent = [box.loc[box["player_id"] == pid, "player_name"].iloc[-1]
                      for pid in regs[regs >= 20].index if pid not in last_played]
            for pl in roster.itertuples():
                pr = box[(box["player_id"] == pl.player_id) & (box["team_code"] == team)]
                proj, reason = project_player(pr, {**ctx, "opp": {}}, opp, None, recent_ids)
                if proj is None:
                    skips.append(dict(game_id=g.game_id, player_id=pl.player_id, player_name=pl.player_name,
                                      reason=reason, created_at=created))
                    continue
                low = proj["n"] < 10 or np.nan_to_num(proj["min_cv"]) > 0.35 or bool(proj["flags"])
                conf = "Χαμηλή" if low else "Μέτρια"
                base = {k: (round(proj[k], 3) if isinstance(proj[k], float) else proj[k])
                        for k in ("proj_min", "season_min", "min_cv", "starter_share", "pace_adj")}
                base.update(flags=proj["flags"], absent_regulars_last_game=absent, model="NB per-minute v2 (όλες οι συμμετοχές, χωρίς προσαρμογή αντιπάλου/pace)")
                for s, st in proj["stats"].items():
                    m, r = st["mean"], st["ratio"]
                    det = json.dumps({**base, **{k: round(v, 3) for k, v in st.items()}}, ensure_ascii=False)
                    for L in np.arange(max(0.5, np.floor(m * 0.4) + 0.5), np.ceil(m * 1.6) + 0.51, 1.0):
                        o, pu, u = dist_probs(m, r, float(L))
                        if not 0.1 < o < 0.9:
                            continue
                        preds.append(dict(game_id=g.game_id, player_id=pl.player_id, player_name=pl.player_name,
                                          team_code=team, opp_code=opp, stat=s, line=float(L), p_over=o,
                                          p_under=u, fair_over=1 / o, fair_under=1 / u, proj_mean=m,
                                          confidence=conf, n_games=proj["n"], details=det, created_at=created))
    ids = fx["game_id"].tolist()
    marks = ",".join("?" * len(ids))
    with conn:
        conn.execute(f"DELETE FROM basket_prop_predictions WHERE game_id IN ({marks})", ids)
        conn.execute(f"DELETE FROM basket_prop_skips WHERE game_id IN ({marks})", ids)
    storage.upsert(conn, "basket_prop_predictions", pd.DataFrame(preds),
                   ["game_id", "player_id", "stat", "line"])
    storage.upsert(conn, "basket_prop_skips", pd.DataFrame(skips), ["game_id", "player_id"])
    return len(preds), len(skips)


def holdout_props(conn, comp, holdout_days=21):
    """Εκπαίδευση χωρίς τις τελευταίες ημέρες. Αφορά μόνο παίκτες που ΤΕΛΙΚΑ έπαιξαν."""
    box = load_box(conn, comp, (date.today() + timedelta(days=1)).isoformat())
    if box.empty:
        return None
    cutoff = (pd.to_datetime(box["game_date"]).max() - pd.Timedelta(days=holdout_days)).strftime("%Y-%m-%d")
    train = box[box["game_date"] < cutoff]
    test = box[(box["game_date"] >= cutoff) & (box["minutes"] >= MIN_PLAY_MIN)]
    if train.empty or test.empty:
        return None
    ctx = league_context(train)
    gtrain = bm.load_games(conn, comp, cutoff)
    fit = bm.fit_bb(gtrain) if len(gtrain) >= bm.MIN_LEAGUE_GAMES else None
    by_player = {pid: d for pid, d in train.groupby("player_id")}
    rows = []
    for t in test.itertuples():
        pr = by_player.get(t.player_id)
        if pr is None:
            continue
        home, away = (t.team_code, t.opp_code) if t.is_home == 1 else (t.opp_code, t.team_code)
        pace = fit.expected(home, away)[2] if (fit and home in fit.index and away in fit.index) else None
        proj, _ = project_player(pr, {**ctx, "opp": {}}, t.opp_code, None, [])
        if proj is None:
            continue
        for s in ("PTS", "REB", "AST", "PRA", "3PM"):
            st = proj["stats"][s]
            actual = sum(getattr(t, c) for c in STATS[s])
            d = _dist(st["mean"], st["ratio"])
            L = np.floor(st["mean"]) + 0.5
            rows.append(dict(stat=s, err=actual - st["mean"], naive=actual - st["avg"],
                             in80=actual <= d.ppf(0.8), p_over=1 - d.cdf(np.floor(L)), over=actual > L))
    if not rows:
        return None
    r = pd.DataFrame(rows)
    return r.groupby("stat").agg(
        δείγμα=("err", "size"),
        MAE_μοντέλου=("err", lambda e: e.abs().mean()),
        MAE_μέσου_όρου_σεζόν=("naive", lambda e: e.abs().mean()),
        κάλυψη_80pct=("in80", "mean"),
        μέση_P_over=("p_over", "mean"),
        πραγματικό_over=("over", "mean")).round(3)


def summary(conn, limit=40):
    p = storage.read_sql(conn, "SELECT p.*, g.game_date FROM basket_prop_predictions p "
                               "JOIN basket_games g USING (game_id) WHERE p.stat IN ('PTS','REB','AST','PRA')")
    if p.empty:
        return "Καμία πρόβλεψη props."
    p["dist"] = (p["p_over"] - 0.5).abs()
    best = p.loc[p.groupby(["game_id", "player_id", "stat"])["dist"].idxmin()]
    best = best.sort_values(["game_date", "team_code", "player_name", "stat"]).head(limit)
    det = best["details"].map(json.loads)
    out = pd.DataFrame({"Ημ/νία": best["game_date"], "Παίκτης": best["player_name"].str[:22],
                        "Ομ": best["team_code"], "Αντ": best["opp_code"], "Stat": best["stat"],
                        "Γραμμή": best["line"], "Πρόβλ": best["proj_mean"].round(1),
                        "P(Over)": best["p_over"].round(3), "FairO": best["fair_over"].round(2),
                        "FairU": best["fair_under"].round(2), "ΜΟ": det.map(lambda d: round(d["avg"], 1)),
                        "Τελ5": det.map(lambda d: round(d["l5"], 1)), "N": best["n_games"],
                        "Conf": best["confidence"], "Σημ.": det.map(lambda d: "; ".join(d["flags"])[:50])})
    return out.to_string(index=False)


def main(argv=None):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    p = argparse.ArgumentParser(description="BETIQ player props")
    p.add_argument("--competitions", nargs="*", default=["E", "U"])
    p.add_argument("--days", type=int, default=7)
    a = p.parse_args(argv)
    conn = storage.connect()
    conn.executescript(bm.DDL + DDL)
    as_of = date.today().isoformat()
    for comp in a.competitions:
        n_p, n_s = predict_props(conn, comp, as_of, a.days)
        print(f"\n[{comp}] γραμμές props={n_p}, παίκτες χωρίς πρόβλεψη={n_s}")
        ho = holdout_props(conn, comp)
        if ho is not None:
            print(f"[{comp}] έλεγχος εκτός δείγματος props (τελευταίες 21 ημέρες):\n{ho.to_string()}")
    print("\n=== PLAYER PROPS (δείγμα, γραμμή κοντά στο 50%) ===")
    print(summary(conn))
    sk = storage.read_sql(conn, "SELECT reason FROM basket_prop_skips")
    if not sk.empty:
        print("\nΛόγοι παράλειψης:\n" + sk["reason"].str.replace(r"\(.*\)", "", regex=True).value_counts().to_string())
    conn.close()


if __name__ == "__main__":
    main()
