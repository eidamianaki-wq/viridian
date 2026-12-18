"""BETIQ — εικονικό ταμείο: κάθε «στοίχημα που αξίζει» καταγράφεται αυτόματα με εικονικά χρήματα, ελέγχεται μετά
τον αγώνα και συγκρίνεται με την τελευταία απόδοση της Pinnacle πριν τον αγώνα. + ποιότητα (calibration) προβλέψεων."""
import math
import numpy as np
import pandas as pd

import predictions as pr
import recommend as rc
import slips as sl
import storage
import ui_data as ud
import value_engine as ve

START, N_PROOF, T_PROOF = 50.0, 100, 2.0
DDL = """CREATE TABLE IF NOT EXISTS paper (key TEXT PRIMARY KEY, made_at TEXT, event_id TEXT, sport TEXT, code TEXT,
    match TEXT, home TEXT, away TEXT, commence TEXT, market TEXT, sel TEXT, line REAL, label TEXT, p REAL, odds REAL,
    need REAL, stake REAL, p_close REAL, clv REAL, status TEXT DEFAULT 'open', profit REAL, settled_at TEXT)"""


def init(conn):
    with conn:
        conn.execute(DDL)


def _iso(x):
    t = pd.Timestamp(x)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def log(conn, data):
    init(conn)
    now, n = storage.utcnow(), 0
    for o in ud.opportunities(data):
        stake = ud.stake(o)
        if stake <= 0:
            continue
        cur = conn.execute(
            "INSERT OR IGNORE INTO paper (key, made_at, event_id, sport, code, match, home, away, commence, market, sel, "
            "line, label, p, odds, need, stake) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (o["key"], now, o["event_id"], o["sport"], o["code"], o["match"], o["home"], o["away"], _iso(o["when"]),
             o["market"], o["sel"], o["line"], o["label"], o["p"], o["betano"], o["need"], stake))
        n += cur.rowcount
    conn.commit()
    return n


def _close_p(conn, r):
    """Πιθανότητα από την τελευταία τιμή Pinnacle πριν τον αγώνα — μόνο αν είναι νεότερη από τη στιγμή της πρότασης."""
    try:
        eid = r["event_id"]
        if r["sport"] == "basketball":
            d = ve._q(conn, "SELECT event_id FROM oa_events WHERE fd_match_id=? LIMIT 1", (str(eid),))
            if d.empty:
                return None
            eid = d.iloc[0, 0]
        s = ve._q(conn, "SELECT * FROM oa_snapshots WHERE event_id=? AND snapshot_at <= ? AND snapshot_at > ? "
                        "ORDER BY snapshot_at DESC LIMIT 1", (eid, r["commence"], r["made_at"]))
        if s.empty:
            return None
        x = s.iloc[0]
        m, sel = r["market"], r["sel"]
        if m == "1X2":
            q = ve.devig_power([x["h"], x["d"], x["a"]])
            return None if q is None else float(q["HDA".index(sel)])
        if m == "ML":
            q = ve.devig_power([x["h"], x["a"]])
            return None if q is None else float(q[0] if sel == "H" else q[1])
        if m == "OU" and pd.notna(x["tot_line"]):
            q = ve.devig_power([x["over"], x["under"]])
            if q is None:
                return None
            po, Lm = float(q[0]), float(x["tot_line"])
            if abs(Lm - r["line"]) > 1e-9:
                po = float(1 - rc._pois.cdf(int(np.floor(r["line"])), rc.lam_from_main(Lm, po)))
            return po if sel == "O" else 1 - po
    except Exception:
        return None
    return None


def settle(conn):
    init(conn)
    n = 0
    for r in ve._q(conn, "SELECT * FROM paper WHERE status='open' AND commence < ?", (storage.utcnow(),)).to_dict("records"):
        if r["clv"] is None or (isinstance(r["clv"], float) and math.isnan(r["clv"])):
            pc = _close_p(conn, r)
            if pc is not None:
                with conn:
                    conn.execute("UPDATE paper SET p_close=?, clv=? WHERE key=?", (pc, r["odds"] * pc - 1, r["key"]))
        leg = dict(when=r["commence"], sport=r["sport"], event_id=r["event_id"], market=r["market"], sel=r["sel"],
                   line=r["line"], key=r["key"])
        o = sl.leg_outcome(conn, leg)
        if o is None or o == "manual":
            continue
        profit = r["stake"] * (r["odds"] - 1) if o else -r["stake"]
        with conn:
            conn.execute("UPDATE paper SET status=?, profit=?, settled_at=? WHERE key=?",
                         ("won" if o else "lost", profit, storage.utcnow(), r["key"]))
        n += 1
    return n


def stats(conn):
    init(conn)
    d = ve._q(conn, "SELECT * FROM paper ORDER BY commence")
    done = d[d["status"].isin(["won", "lost"])] if not d.empty else d
    n = len(done)
    staked = float(done["stake"].sum()) if n else 0.0
    profit = float(done["profit"].sum()) if n else 0.0
    clv = done["clv"].dropna() if n else pd.Series(dtype=float)
    t = None
    if len(clv) >= 2 and clv.std(ddof=1) > 0:
        t = float(clv.mean() / (clv.std(ddof=1) / math.sqrt(len(clv))))
    if n >= N_PROOF and t is not None and t >= T_PROOF:
        verdict = "proven"
    elif n >= N_PROOF and t is not None and t <= -T_PROOF:
        verdict = "negative"
    else:
        verdict = "testing"
    curve = pd.DataFrame()
    if n:
        curve = pd.DataFrame({"Υπόλοιπο (€)": START + done["profit"].cumsum().values},
                             index=pd.to_datetime(done["commence"]).dt.tz_convert("Europe/Athens").values)
    return dict(n=n, open=int((d["status"] == "open").sum()) if not d.empty else 0,
                won=int((done["status"] == "won").sum()) if n else 0, staked=staked, profit=profit,
                roi=profit / staked if staked else None, balance=START + profit,
                clv=float(clv.mean()) if len(clv) else None, clv_n=len(clv), t=t, verdict=verdict, curve=curve, rows=d)


def _settled_preds(conn):
    with conn:
        conn.execute(pr.DDL)
    d = ve._q(conn, "SELECT * FROM pred_log WHERE status IN ('won','lost')")
    if not d.empty:
        d["win"] = (d["status"] == "won").astype(float)
    return d


def calibration(conn):
    d = _settled_preds(conn)
    if d.empty:
        return pd.DataFrame()
    bins = [0, .4, .5, .6, .7, .8, .9, 1.0001]
    labels = ["<40%", "40–50%", "50–60%", "60–70%", "70–80%", "80–90%", "90%+"]
    d["bin"] = pd.cut(d["p"], bins, labels=labels, right=False)
    g = d.groupby("bin", observed=True).agg(n=("win", "size"), said=("p", "mean"), came=("win", "mean"))
    return pd.DataFrame({"Προβλέψεις": g["n"], "Είπαμε": (g["said"] * 100).round(0),
                         "Βγήκε": (g["came"] * 100).round(0)}, index=g.index.astype(str))


def breakdown(conn, by):
    d = _settled_preds(conn)
    if d.empty:
        return pd.DataFrame()
    key = d["league"].map(ud.comp_name) if by == "league" else d["market"].map(lambda m: pr.MARKET_NAME.get(m, m))
    g = d.groupby(key).agg(n=("win", "size"), hit=("win", "mean"), exp=("p", "mean"))
    return pd.DataFrame({"Προβλέψεις": g["n"], "Πέτυχαν": g["hit"].map(lambda x: f"{x:.0%}"),
                         "Αναμενόταν": g["exp"].map(lambda x: f"{x:.0%}")}).sort_values("Προβλέψεις", ascending=False)
