"""BETIQ — Στάδιο 3: value engine.

Πηγές πιθανότητας (επιλογή βάσει των backtests του Σταδίου 4):
  • Ποδόσφαιρο 1Χ2 / Over-Under 2.5 / κύρια γραμμή Asian Handicap: δίκαιη τιμή Pinnacle χωρίς γκανιότα
    (μέθοδος power, η πιο ακριβής στο backtest). Dixon-Coles/Elo δεν ξεπέρασαν την αγορά → «Μόνο ανάλυση».
  • Μπάσκετ & player props: μοντέλα BETIQ, μη επαληθεύσιμα έναντι αγοράς → αυστηρότερο κατώφλι.
EV = (1 − push)·(p·απόδοση − 1). Η υψηλή πιθανότητα μόνη της ΔΕΝ είναι value.
«Strong Value» μόνο από πηγή που επαληθεύτηκε με θετικό CLV στα δικά σου στοιχήματα.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import config
import storage

USER_DB = Path(os.getenv("BETIQ_USER_DB", str(config.DATA_DIR / "user.db")))
DEFAULT_BOOKMAKER = "Novibet"
MAX_ODDS = 5.0
MIN_EDGE = {"market_ref_pinnacle": 0.02, "bb_ratings_v1": 0.05, "props_nb_v2": 0.05}
CALIBRATION_MARGIN = {"props_nb_v2": 0.02}
REF_MAX_AGE_H = 24
STALE_PENALTY_PER_12H = 0.005
VALIDATION_MIN_BETS = 100
MODEL_STATUS = {
    "market_ref_pinnacle": ("pending", "Backtest 2022–26 (bet365 ως δείκτης): θετικό αλλά όχι στατιστικά σημαντικό "
                                      "ROI. Επαληθεύεται με το CLV των δικών σου στοιχημάτων."),
    "dixon_coles_v1": ("rejected", "Backtest 2024–26: χειρότερο από Pinnacle closing σε 6/6 πρωταθλήματα, CLV −6%."),
    "elo_v1": ("rejected", "Backtest 2024–26: χειρότερο από Pinnacle closing."),
    "bb_ratings_v1": ("unverifiable", "Καλύτερο από απλούς κανόνες (734 αγώνες)· χωρίς ιστορικές αποδόσεις μπάσκετ."),
    "props_nb_v2": ("unverifiable", "Ελαφρώς καλύτερο από μέσο όρο σεζόν (~13.700 εμφανίσεις)· χωρίς ιστορικές αποδόσεις."),
}
STATUS_LABEL = {"validated": "Επαληθευμένο (CLV)", "pending": "Σε αξιολόγηση",
                "unverifiable": "Μη επαληθεύσιμο έναντι αγοράς", "rejected": "Δεν ξεπερνά την αγορά"}
PROP_STATS = ("PTS", "REB", "AST", "PR", "PA", "RA", "PRA", "3PM", "STL", "BLK")
OUTCOME_SETS = {"1X2": {"H", "D", "A"}, "DC": {"1X", "12", "X2"}, "DNB": {"H", "A"}, "OU": {"O", "U"},
                "BTTS": {"Y", "N"}, "TEAM_H": {"O", "U"}, "TEAM_A": {"O", "U"}, "AH": {"H", "A"},
                "HT_1X2": {"H", "D", "A"}, "HT_OU": {"O", "U"}, "CS": None,
                "ML": {"H", "A"}, "HCP": {"H", "A"}, "TOT": {"O", "U"}, "TT_H": {"O", "U"}, "TT_A": {"O", "U"},
                **{s: {"O", "U"} for s in PROP_STATS}}
SPORT_MARKETS = {"football": ["1X2", "DC", "DNB", "OU", "BTTS", "TEAM_H", "TEAM_A", "AH", "HT_1X2", "HT_OU", "CS"],
                 "basketball": ["ML", "HCP", "TOT", "TT_H", "TT_A"], "props": list(PROP_STATS)}
CLASS_ORDER = {"Strong Value": 0, "Potential Value": 1, "No Value": 2, "Negative Value": 3,
               "Μόνο ανάλυση": 4, "Χωρίς πρόβλεψη": 5}

USER_SCHEMA = """
CREATE TABLE IF NOT EXISTS odds_entries (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT, entered_at TEXT NOT NULL,
    sport TEXT NOT NULL, event_id TEXT NOT NULL, event_label TEXT, event_date TEXT, competition TEXT,
    market TEXT NOT NULL, selection TEXT NOT NULL, line REAL NOT NULL DEFAULT 0,
    player_id TEXT, player_name TEXT, odds REAL NOT NULL, bookmaker TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS bets (
    bet_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, kind TEXT NOT NULL,
    entry_id INTEGER, sport TEXT, event_id TEXT, event_label TEXT, event_date TEXT, competition TEXT,
    market TEXT, selection TEXT, line REAL, player_id TEXT, player_name TEXT, bookmaker TEXT,
    odds REAL NOT NULL, stake REAL NOT NULL, model TEXT, model_prob REAL, ev REAL, value_class TEXT,
    status TEXT NOT NULL DEFAULT 'open', return_amount REAL, settled_at TEXT, clv REAL, note TEXT, combo_legs TEXT
);
CREATE TABLE IF NOT EXISTS bankroll_settings (key TEXT PRIMARY KEY, value TEXT);
"""


def connect_user(path=None):
    p = Path(path or USER_DB)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, timeout=30)
    conn.executescript(USER_SCHEMA)
    return conn


def _q(conn, sql, params=()):
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def devig_power(odds):
    """Αφαίρεση γκανιότας με τη μέθοδο power: p_i = (1/o_i)^k με Σp = 1."""
    q = np.array([1 / o if (o is not None and np.isfinite(o) and o > 1) else np.nan for o in odds], float)
    if not np.all(np.isfinite(q)):
        return None
    k = 1.0
    for _ in range(60):
        qk = q ** k
        f = qk.sum() - 1
        if abs(f) < 1e-13:
            break
        k -= f / (qk * np.log(q)).sum()
    p = q ** k
    return p / p.sum()


def add_odds(uconn, sport, event_id, market, selection, odds, line=0.0, event_label=None, event_date=None,
             competition=None, player_id=None, player_name=None, bookmaker=DEFAULT_BOOKMAKER, note=None):
    odds = float(odds)
    if not 1.01 <= odds <= 1000:
        raise ValueError("Η απόδοση πρέπει να είναι από 1.01 έως 1000.")
    if market not in SPORT_MARKETS.get(sport, []):
        raise ValueError(f"Η αγορά {market} δεν υπάρχει για {sport}.")
    if market == "CS":
        if not re.fullmatch(r"\d+-\d+", str(selection)):
            raise ValueError("Το σκορ γράφεται π.χ. 2-1.")
    elif str(selection) not in OUTCOME_SETS[market]:
        raise ValueError(f"Μη έγκυρη επιλογή {selection} για {market}.")
    if sport == "props" and not player_id:
        raise ValueError("Για player props απαιτείται παίκτης.")
    with uconn:
        cur = uconn.execute(
            "INSERT INTO odds_entries (entered_at, sport, event_id, event_label, event_date, competition, market, "
            "selection, line, player_id, player_name, odds, bookmaker, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (storage.utcnow(), sport, event_id, event_label, event_date, competition, market, str(selection),
             float(line or 0), player_id, player_name, odds, bookmaker, note))
    return cur.lastrowid


def delete_odds(uconn, entry_id):
    with uconn:
        uconn.execute("DELETE FROM odds_entries WHERE entry_id=?", (int(entry_id),))


def source_status(model, uconn=None):
    """Στατική κατάσταση από τα backtests + αυτόματη επαλήθευση από το CLV των δικών σου στοιχημάτων."""
    status, note = MODEL_STATUS.get(model, ("pending", ""))
    if uconn is not None and status in ("pending", "unverifiable"):
        b = _q(uconn, "SELECT clv FROM bets WHERE model=? AND clv IS NOT NULL AND status!='open'", (model,))
        n = len(b)
        if n >= VALIDATION_MIN_BETS:
            m, sd = float(b["clv"].mean()), float(b["clv"].std(ddof=1))
            t = m / (sd / np.sqrt(n)) if sd > 0 else 0.0
            if t >= 2:
                return "validated", f"Θετικό CLV σε {n} δικά σου στοιχήματα (μέσο {m:+.1%}, t={t:.1f})."
            if m <= 0:
                return "rejected", f"Μη θετικό CLV σε {n} δικά σου στοιχήματα (μέσο {m:+.1%})."
        note = f"{note} Στοιχήματα με CLV: {n}/{VALIDATION_MIN_BETS}."
    return status, note


def _fd_match_id(dconn, event_id):
    """Αντιστοίχιση αγώνα The Odds API → football-data.co.uk (αποτέλεσμα, CLV, ανάλυση)."""
    m = _q(dconn, "SELECT fd_match_id FROM oa_events WHERE event_id=?", (event_id,))
    if not m.empty and isinstance(m.iloc[0, 0], str) and m.iloc[0, 0]:
        return m.iloc[0, 0]
    return event_id


def _ref_result(odds, sels, selection, snapshot_at, source):
    odds = [_f(x) for x in odds]
    p = devig_power(odds)
    if p is None or selection not in sels:
        return None
    age_h = max(0.0, (pd.Timestamp.now(tz="UTC") - pd.Timestamp(snapshot_at)).total_seconds() / 3600)
    return dict(model="market_ref_pinnacle", p_eff=float(p[sels.index(selection)]), p_low=np.nan, push=0.0,
                confidence="—", n_train=None, data_asof=snapshot_at,
                details={"pinnacle": [round(x, 3) for x in odds], "devig": "power", "age_h": round(age_h, 1),
                         "source": source})


def _market_ref(dconn, event_id, market, selection, line):
    """Δίκαιη τιμή Pinnacle: 1) τρέχουσα από The Odds API · 2) εναλλακτικά από football-data fixtures."""
    if market not in ("1X2", "OU", "AH"):
        return None
    line = float(line)
    s = _q(dconn, "SELECT * FROM oa_snapshots WHERE event_id=? ORDER BY snapshot_at DESC LIMIT 1", (event_id,))
    if not s.empty:
        r = s.iloc[0]
        if market == "1X2":
            return _ref_result([r["h"], r["d"], r["a"]], ["H", "D", "A"], selection, r["snapshot_at"], "The Odds API")
        if market == "OU" and np.isfinite(_f(r["tot_line"])) and abs(line - float(r["tot_line"])) < 1e-9:
            return _ref_result([r["over"], r["under"]], ["O", "U"], selection, r["snapshot_at"], "The Odds API")
        return None
    r = _q(dconn, "SELECT * FROM football_market_ref WHERE match_id=? ORDER BY snapshot_at DESC LIMIT 1", (event_id,))
    if r.empty:
        return None
    r = r.iloc[0]
    if market == "1X2":
        return _ref_result([r["ps_h"], r["ps_d"], r["ps_a"]], ["H", "D", "A"], selection, r["snapshot_at"], "football-data")
    if market == "OU" and abs(line - 2.5) < 1e-9:
        return _ref_result([r["ps_o25"], r["ps_u25"]], ["O", "U"], selection, r["snapshot_at"], "football-data")
    if market == "AH":
        hl = _f(r.get("ah_line"))
        if np.isfinite(hl) and ((selection == "H" and abs(line - hl) < 1e-9) or (selection == "A" and abs(line + hl) < 1e-9)):
            return _ref_result([r["ps_ahh"], r["ps_aha"]], ["H", "A"], selection, r["snapshot_at"], "football-data")
    return None


def _football_pred(dconn, event_id, market, selection, line):
    rows = _q(dconn, "SELECT * FROM football_predictions WHERE match_id=? AND market=? AND selection=? "
                     "AND ABS(line-?)<1e-6", (event_id, market, selection, float(line)))
    if rows.empty:
        return None
    dc = rows[rows["model"] == "dixon_coles_v1"]
    r = (dc if not dc.empty else rows).iloc[0]
    det = json.loads(r["details"] or "{}")
    push = _f(det.get("push", 0.0)) if market in ("DNB", "AH") else 0.0
    return dict(model=r["model"], p_eff=_f(r["prob"]), p_low=_f(r["prob_low"]),
                push=0.0 if np.isnan(push) else push, confidence=r["confidence"], n_train=r["n_train"],
                data_asof=r["data_asof"], details=det)


def _basket_pred(dconn, event_id, market, selection, line):
    rows = _q(dconn, "SELECT * FROM basket_predictions WHERE game_id=? AND market=? AND selection=? "
                     "AND ABS(line-?)<1e-6", (event_id, market, selection, float(line)))
    if not rows.empty:
        r = rows.iloc[0]
        return dict(model=r["model"], p_eff=_f(r["prob"]), p_low=_f(r["prob_low"]), push=0.0,
                    confidence=r["confidence"], n_train=r["n_train"], data_asof=r["data_asof"],
                    details=json.loads(r["details"] or "{}"))
    anyr = _q(dconn, "SELECT * FROM basket_predictions WHERE game_id=? LIMIT 1", (event_id,))
    if anyr.empty or market not in ("HCP", "TOT", "TT_H", "TT_A"):
        return None
    import basketball_models as bm
    r = anyr.iloc[0]
    det = json.loads(r["details"] or "{}")
    line = float(line)
    if market == "HCP":
        o, pu, u = bm.line_probs(det["margin_mean"], det["sd_margin"], -line if selection == "H" else line)
        win = o if selection == "H" else u
    else:
        mean, sd = {"TOT": (det["total_mean"], det["sd_total"]), "TT_H": (det["home_pts"], det["sd_team"]),
                    "TT_A": (det["away_pts"], det["sd_team"])}[market]
        o, pu, u = bm.line_probs(mean, sd, line)
        win = o if selection == "O" else u
    if pu >= 1:
        return None
    return dict(model=r["model"], p_eff=win / (1 - pu), p_low=np.nan, push=pu,
                confidence=f"{r['confidence']} · γραμμή εκτός πλέγματος", n_train=r["n_train"],
                data_asof=r["data_asof"], details=det)


def _prop_pred(dconn, event_id, player_id, stat, selection, line):
    rows = _q(dconn, "SELECT * FROM basket_prop_predictions WHERE game_id=? AND player_id=? AND stat=? LIMIT 1",
              (event_id, player_id, stat))
    if rows.empty:
        return None
    import player_props as pp
    r = rows.iloc[0]
    det = json.loads(r["details"] or "{}")
    o, pu, u = pp.dist_probs(float(det["mean"]), float(det["ratio"]), float(line))
    if pu >= 1:
        return None
    return dict(model="props_nb_v2", p_eff=(o if selection == "O" else u) / (1 - pu), p_low=np.nan, push=pu,
                confidence=r["confidence"], n_train=r["n_games"], data_asof=None, details=det)


def data_quality(dconn, sport, event_id):
    if sport == "football":
        c = _q(dconn, "SELECT competition_code AS c FROM football_matches WHERE match_id=?",
               (_fd_match_id(dconn, event_id),))
        if c.empty:
            c = _q(dconn, "SELECT fd_code AS c FROM oa_events WHERE event_id=?", (event_id,))
        tbl, order = "quality_football", '"Τελευταίος αγώνας"'
    else:
        c = _q(dconn, "SELECT competition AS c FROM basket_games WHERE game_id=?", (event_id,))
        tbl, order = "quality_basketball", '"Σεζόν"'
    if c.empty:
        return "—"
    q = _q(dconn, f'SELECT "Βαθμός" AS g FROM {tbl} WHERE "Κωδικός"=? ORDER BY {order} DESC LIMIT 1',
           (c["c"].iloc[0],))
    return str(q["g"].iloc[0]) if not q.empty else "—"


def classify(ev, ev_cons, odds, quality_ok, status, confidence, min_edge, age_ok=True):
    if ev is None or not np.isfinite(ev):
        return "Χωρίς πρόβλεψη"
    if status == "rejected":
        return "Μόνο ανάλυση"
    if ev < 0:
        return "Negative Value"
    if ev < min_edge or odds > MAX_ODDS:
        return "No Value"
    strong = (age_ok and ev_cons is not None and np.isfinite(ev_cons) and ev_cons >= 0 and quality_ok
              and status == "validated" and not str(confidence).startswith("Χαμηλή"))
    return "Strong Value" if strong else "Potential Value"


def _reasons(pr):
    d, m = pr["details"], pr["model"]
    try:
        if m == "market_ref_pinnacle":
            return f"Δίκαιη τιμή από Pinnacle {d['pinnacle']} (χωρίς γκανιότα, power)"
        if m in ("dixon_coles_v1", "elo_v1"):
            if "lambda" in d:
                return f"Αναμ. γκολ {d['lambda']:.2f}–{d['mu']:.2f} (Dixon-Coles)"
            return f"Elo {d.get('elo_home')} έναντι {d.get('elo_away')}"
        if m == "bb_ratings_v1":
            return f"Προβλ. σκορ {d.get('home_pts')}–{d.get('away_pts')} · pace {d.get('pace')} · σ διαφοράς {d.get('sd_margin')}"
        s = f"Προβολή {d['mean']:.1f} · ΜΟ {d['avg']:.1f} · τελ.5 {d['l5']:.1f} · λεπτά {d['proj_min']:.1f}"
        return s + (" · ⚠ " + "; ".join(d["flags"]) if d.get("flags") else "")
    except Exception:
        return ""


def evaluate_entry(e, dconn, uconn=None, status_cache=None):
    status_cache = {} if status_cache is None else status_cache
    sport, market, sel = e["sport"], e["market"], str(e["selection"])
    line, odds = float(e.get("line") or 0), float(e["odds"])
    if sport == "football":
        pr = (_market_ref(dconn, e["event_id"], market, sel, line)
              or _football_pred(dconn, _fd_match_id(dconn, e["event_id"]), market, sel, line))
    elif sport == "basketball":
        pr = _basket_pred(dconn, e["event_id"], market, sel, line)
    else:
        pr = _prop_pred(dconn, e["event_id"], e.get("player_id"), market, sel, line)
    quality = data_quality(dconn, "football" if sport == "football" else "basketball", e["event_id"])
    out = dict(source=None, p_eff=np.nan, p_cons=np.nan, push=0.0, fair_odds=np.nan, ev=np.nan, ev_cons=np.nan,
               confidence="—", quality=quality, source_status="—", status_note="", n_train=None, data_asof=None,
               reasons="Δεν υπάρχει πρόβλεψη για αυτή την επιλογή/γραμμή.", warnings="", value_class="Χωρίς πρόβλεψη")
    if pr is None or not np.isfinite(pr["p_eff"]):
        return out
    model = pr["model"]
    if model not in status_cache:
        status_cache[model] = source_status(model, uconn)
    status, note = status_cache[model]
    p, push = pr["p_eff"], pr["push"]
    ev = (1 - push) * (p * odds - 1)
    warnings = []
    cands = [pr["p_low"]] if np.isfinite(pr["p_low"]) else []
    margin = CALIBRATION_MARGIN.get(model, 0.0)
    if margin:
        cands.append(p - margin)
        warnings.append(f"γνωστό σφάλμα βαθμονόμησης ±{margin:.0%}")
    p_cons = min(cands) if cands else (p if model == "market_ref_pinnacle" else np.nan)
    ev_cons = (1 - push) * (p_cons * odds - 1) if np.isfinite(p_cons) else np.nan
    age_ok = True
    if model == "market_ref_pinnacle":
        age = pr["details"]["age_h"]
        ev_cons -= STALE_PENALTY_PER_12H * age / 12
        age_ok = age <= REF_MAX_AGE_H
        warnings.append(f"τιμή αναφοράς {age:.0f} ωρών" + (" — παλιά" if not age_ok else ""))
    if odds > MAX_ODDS:
        warnings.append(f"απόδοση > {MAX_ODDS:g}: αναξιόπιστη περιοχή στο backtest")
    if status == "unverifiable":
        warnings.append("μοντέλο μη επαληθευμένο έναντι αγοράς")
    out.update(source=model, p_eff=p, p_cons=p_cons, push=push, fair_odds=1 / p if p > 0 else np.inf, ev=ev,
               ev_cons=ev_cons, confidence=pr["confidence"], source_status=STATUS_LABEL.get(status, status),
               status_note=note, n_train=pr["n_train"], data_asof=pr["data_asof"], reasons=_reasons(pr),
               warnings="; ".join(warnings))
    out["value_class"] = classify(ev, ev_cons, odds, quality[:1] in ("A", "B"), status, pr["confidence"],
                                  MIN_EDGE.get(model, 0.05), age_ok)
    return out


def add_market_margin(df):
    df = df.copy()
    df["implied"] = 1 / df["odds"]
    df["margin"] = np.nan
    df["implied_novig"] = np.nan
    if df.empty:
        return df
    line = df["line"].astype(float)
    kl = np.where(df["market"].isin(["HCP", "AH"]) & (df["selection"] == "A"), -line, line) + 0.0
    df["_k"] = [f"{a}|{b}|{c}|{d:.2f}|{e}" for a, b, c, d, e in
                zip(df["event_id"], df["market"], df["player_id"].fillna(""), kl, df["bookmaker"].fillna(""))]
    latest = df.sort_values("entered_at", ascending=False).drop_duplicates(["_k", "selection"])
    for _, g in latest.groupby("_k"):
        mk = g["market"].iloc[0]
        need = OUTCOME_SETS.get(mk)
        if not need or mk == "DC" or not need <= set(g["selection"]):
            continue
        g = g[g["selection"].isin(need)]
        p = devig_power(list(g["odds"]))
        if p is None:
            continue
        over = float((1 / g["odds"]).sum() - 1)
        for eid, v in zip(g["entry_id"], p):
            df.loc[df["entry_id"] == eid, ["margin", "implied_novig"]] = [over, float(v)]
    return df.drop(columns="_k")


def evaluate_all(uconn, dconn, upcoming_only=True):
    e = _q(uconn, "SELECT * FROM odds_entries ORDER BY entered_at DESC")
    if e.empty:
        return e
    if upcoming_only:
        e = e[e["event_date"].isna() | (e["event_date"] >= date.today().isoformat())]
    cache = {}
    rows = [{**r, **evaluate_entry(r, dconn, uconn, cache)} for r in e.to_dict("records")]
    df = add_market_margin(pd.DataFrame(rows))
    df["prob_diff"] = df["p_eff"] - df["implied_novig"].fillna(df["implied"])
    df["_o"] = df["value_class"].map(CLASS_ORDER)
    return (df.sort_values(["_o", "ev_cons", "ev"], ascending=[True, False, False], na_position="last")
              .drop(columns="_o").reset_index(drop=True))
