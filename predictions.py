"""BETIQ — προβλέψεις ανά αγώνα και δημόσιο ιστορικό επιτυχίας.
1Χ2 και γκολ: από την τιμή της αγοράς (Pinnacle) · Goal-Goal και πιθανότερο σκορ: Dixon-Coles ·
κόρνερ/κάρτες: μοντέλο ομάδων · μπάσκετ: μοντέλο μπάσκετ. Υψηλή πιθανότητα ΔΕΝ σημαίνει αξία.
"""
import numpy as np
import pandas as pd

import builder as bl
import count_models as cm
import odds_api as oa
import recommend as rc
import storage
import value_engine as ve

DDL = """CREATE TABLE IF NOT EXISTS pred_log (pred_key TEXT PRIMARY KEY, made_at TEXT, event_id TEXT, sport TEXT,
    league TEXT, match TEXT, commence_time TEXT, market TEXT, sel TEXT, line REAL, label TEXT, p REAL, odds REAL,
    status TEXT DEFAULT 'open', settled_at TEXT)"""
MARKET_NAME = {"1X2": "Τελικό αποτέλεσμα", "OU": "Γκολ Πάνω/Κάτω 2.5", "BTTS": "Σκοράρουν και οι δύο",
               "ML": "Νικητής (μπάσκετ)", "TOT": "Σύνολο πόντων (μπάσκετ)"}


def _ou_market(conn, eid, L):
    s = ve._q(conn, "SELECT over, under, tot_line FROM oa_snapshots WHERE event_id=? ORDER BY snapshot_at DESC LIMIT 1", (eid,))
    if s.empty or pd.isna(s["tot_line"].iloc[0]):
        return None
    q = ve.devig_power([s["over"].iloc[0], s["under"].iloc[0]])
    if q is None:
        return None
    Lm = float(s["tot_line"].iloc[0])
    if abs(Lm - L) < 1e-9:
        return float(q[0])
    return float(1 - rc._pois.cdf(int(np.floor(L)), rc.lam_from_main(Lm, float(q[0]))))


def _betano(conn, eid, market, sel, line):
    b = ve._q(conn, "SELECT * FROM oa_book_snapshots WHERE event_id=? AND bookmaker LIKE '%betano%' "
                    "ORDER BY snapshot_at DESC LIMIT 1", (eid,))
    if b.empty:
        return None
    r = b.iloc[0]
    v = None
    if market == "1X2":
        v = r[{"H": "h", "D": "d", "A": "a"}[sel]]
    elif market == "OU" and pd.notna(r["tot_line"]) and abs(r["tot_line"] - line) < 1e-9:
        v = r["over" if sel == "O" else "under"]
    return float(v) if v is not None and pd.notna(v) else None


def _pick(e, market, sel, line, label, p, src):
    return dict(event_id=e["event_id"], sport=e["sport"], key=e["key"], code=e["code"], home=e["home"], away=e["away"],
                match=e["match"], when=e["sort"], market=market, sel=sel, line=float(line), label=label, p=float(p), src=src)


def football_card(conn, e):
    leg = lambda m, s, L=0.0: {**e, "market": m, "sel": s, "line": L, "player_id": None, "player_name": None, "stat": None}
    card = dict(e, picks=[], cols={})
    ps = {s: bl.leg_prob(conn, leg("1X2", s))[0] for s in "HDA"}
    if all(v is not None for v in ps.values()):
        s = max(ps, key=ps.get)
        lab = bl.choices(e, "1X2")[s]
        card["picks"].append(_pick(e, "1X2", s, 0, lab, ps[s], "αγορά"))
        card["cols"]["Τελικό αποτέλεσμα"] = f"{lab} ({ps[s]:.0%})"
        dc = {"1X": ps["H"] + ps["D"], "X2": ps["A"] + ps["D"], "12": ps["H"] + ps["A"]}
        d = max(dc, key=dc.get)
        card["picks"].append(_pick(e, "DC", d, 0, bl.choices(e, "DC")[d], dc[d], "αγορά"))
    for L in (1.5, 2.5, 3.5):
        po = _ou_market(conn, e["event_id"], L)
        if po is None:
            continue
        s, p = ("O", po) if po >= 0.5 else ("U", 1 - po)
        lab = f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} γκολ"
        card["picks"].append(_pick(e, "OU", s, L, lab, p, "αγορά"))
        if L == 2.5:
            card["cols"]["Γκολ 2.5"] = f"{lab.split(' από')[0]} ({p:.0%})"
    pb, _ = bl.leg_prob(conn, leg("BTTS", "Y"))
    if pb is not None:
        s, p = ("Y", pb) if pb >= 0.5 else ("N", 1 - pb)
        card["picks"].append(_pick(e, "BTTS", s, 0, "Σκοράρουν και οι δύο" if s == "Y" else "Δεν σκοράρουν και οι δύο", p, "μοντέλο"))
        card["cols"]["Goal-Goal"] = f"{'Ναι' if s == 'Y' else 'Όχι'} ({p:.0%})"
    h, a = bl.fd_name(conn, e["code"], e["home"]), bl.fd_name(conn, e["code"], e["away"])
    if h and a:
        for stat, name in (("CORNERS", "Κόρνερ"), ("CARDS", "Κάρτες")):
            f = cm.fit(conn, e["code"], stat)
            if f and h in f["teams"] and a in f["teams"]:
                th, ta = f["teams"][h], f["teams"][a]
                exp = f["mh"] * th["att_h"] * ta["def_a"] + f["ma"] * ta["att_a"] * th["def_h"]
                L = float(np.floor(exp) + 0.5)
                po = cm.prob(conn, e["code"], stat, h, a, L, "O")
                s, p = ("O", po) if po >= 0.5 else ("U", 1 - po)
                what = "κόρνερ" if stat == "CORNERS" else "κίτρινες κάρτες"
                card["cols"][name] = f"~{exp:.1f} · {'Πάνω' if s == 'O' else 'Κάτω'} {L:g} ({p:.0%})"
                card["picks"].append(_pick(e, stat, s, L, f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} {what}", p, "μοντέλο"))
        mt = bl._matrix(conn, leg("1X2", "H"))
        if mt is not None:
            M = mt[0]
            i, j = np.unravel_index(int(np.argmax(M)), M.shape)
            card["cols"]["Πιθανότερο σκορ"] = f"{i}-{j} ({M[i, j]:.0%})"
    return card


def basket_card(conn, e):
    d = bl._bdet(conn, e["event_id"])
    if d is None:
        return None
    leg = lambda m, s, L=0.0: {**e, "market": m, "sel": s, "line": L, "player_id": None, "player_name": None, "stat": None}
    card = dict(e, picks=[], cols={})
    ph = bl.leg_prob(conn, leg("ML", "H"))[0]
    s, p = ("H", ph) if ph >= 0.5 else ("A", 1 - ph)
    lab = bl.choices(e, "ML")[s]
    card["picks"].append(_pick(e, "ML", s, 0, lab, p, "μοντέλο"))
    card["cols"]["Νικητής"] = f"{lab} ({p:.0%})"
    card["cols"]["Προβλεπόμενο σκορ"] = f"{d['home_pts']:.0f}-{d['away_pts']:.0f}"
    L = float(np.floor(d["total_mean"]) + 0.5)
    po = bl.leg_prob(conn, leg("TOT", "O", L))[0]
    s, p = ("O", po) if po >= 0.5 else ("U", 1 - po)
    lab = f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} πόντους"
    card["picks"].append(_pick(e, "TOT", s, L, lab, p, "μοντέλο"))
    card["cols"]["Σύνολο πόντων"] = f"{lab} ({p:.0%})"
    return card


def cards(conn, days=3):
    ev = bl.events(conn, days)
    out = []
    for e in ev.to_dict("records") if not ev.empty else []:
        c = football_card(conn, e) if e["sport"] == "football" else basket_card(conn, e)
        if c and c["picks"]:
            out.append(c)
    return out


def top(cs, min_p=0.70, per_event=2):
    rows = []
    for c in cs:
        ps = sorted([p for p in c["picks"] if p["p"] >= min_p and p["p"] < 0.97], key=lambda x: -x["p"])[:per_event]
        rows += ps
    return sorted(rows, key=lambda x: -x["p"])


def log(conn, cs):
    with conn:
        conn.execute(DDL)
    now, n = storage.utcnow(), 0
    for c in cs:
        for p in c["picks"]:
            if p["market"] not in MARKET_NAME or (p["market"] == "OU" and p["line"] != 2.5):
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO pred_log (pred_key, made_at, event_id, sport, league, match, commence_time, market, "
                "sel, line, label, p, odds, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'open')",
                (f"{p['event_id']}|{p['market']}|{p['line']:g}", now, p["event_id"], p["sport"], p["code"], p["match"],
                 p["when"], p["market"], p["sel"], p["line"], p["label"], p["p"],
                 _betano(conn, p["event_id"], p["market"], p["sel"], p["line"]) if p["sport"] == "football" else None))
            n += cur.rowcount
    conn.commit()
    return n


def _score(conn, sport, eid):
    if sport == "basketball":
        b = ve._q(conn, "SELECT home_score, away_score FROM basket_games WHERE game_id=? AND played=1", (eid,))
        if not b.empty:
            return float(b.iloc[0, 0]), float(b.iloc[0, 1])
    return rc.score(conn, eid)


def _hit(m, s, L, hs, as_):
    if m == "1X2":
        return s == ("H" if hs > as_ else "D" if hs == as_ else "A")
    if m == "ML":
        return (hs > as_) == (s == "H")
    if m in ("OU", "TOT"):
        return (hs + as_ > L) == (s == "O")
    if m == "BTTS":
        return (hs > 0 and as_ > 0) == (s == "Y")
    return None


def settle(conn):
    with conn:
        conn.execute(DDL)
    oa.link_events(conn)
    rc._link_basket(conn)
    n = 0
    for x in ve._q(conn, "SELECT * FROM pred_log WHERE status='open' AND commence_time < ?", (storage.utcnow(),)).to_dict("records"):
        sc = _score(conn, x["sport"], x["event_id"])
        if sc is None:
            continue
        h = _hit(x["market"], x["sel"], x["line"], *sc)
        if h is None:
            continue
        with conn:
            conn.execute("UPDATE pred_log SET status=?, settled_at=? WHERE pred_key=?",
                         ("won" if h else "lost", storage.utcnow(), x["pred_key"]))
        n += 1
    return n


def summary(conn, days):
    with conn:
        conn.execute(DDL)
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    d = ve._q(conn, "SELECT * FROM pred_log WHERE status!='open' AND commence_time >= ?", (since,))
    if d.empty:
        return pd.DataFrame()
    d["win"] = (d["status"] == "won").astype(float)
    d["profit"] = np.where(d["odds"].notna(), np.where(d["win"] == 1, d["odds"] - 1, -1.0), np.nan)
    g = d.groupby("market").agg(n=("win", "size"), hit=("win", "mean"), exp=("p", "mean"),
                                n_odds=("profit", "count"), profit=("profit", "sum"))
    return pd.DataFrame({"Αγορά": g.index.map(lambda m: MARKET_NAME.get(m, m)), "Προβλέψεις": g["n"],
                         "Πέτυχαν": g["hit"].map(lambda x: f"{x:.0%}"), "Αναμενόταν": g["exp"].map(lambda x: f"{x:.0%}"),
                         "Αν έπαιζες €1 στη Stoiximan": [f"€{p:+.2f} ({k} στοιχήματα)" if k else "—"
                                                         for p, k in zip(g["profit"], g["n_odds"])]})
