"""BETIQ — αποθηκευμένα δελτία: αποθήκευση, αλλαγές, διαγραφή, αυτόματος έλεγχος αποτελέσματος."""
import json
import numpy as np
import pandas as pd

import odds_api as oa
import predictions as pr
import recommend as rc
import storage
import ui_data as ud
import value_engine as ve

DDL = """CREATE TABLE IF NOT EXISTS slips (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, created_at TEXT,
    updated_at TEXT, legs TEXT, prob REAL, need REAL, stake REAL, odds REAL, played INTEGER DEFAULT 0,
    status TEXT DEFAULT 'open', result TEXT, settled_at TEXT)"""


def init(conn):
    with conn:
        conn.execute(DDL)


def count(conn):
    init(conn)
    return conn.execute("SELECT COUNT(*) FROM slips").fetchone()[0]


def save(conn, name, legs, prob, stake, odds=None, slip_id=None):
    init(conn)
    now = storage.utcnow()
    js = json.dumps(legs, ensure_ascii=False)
    nd = ud.need(prob) if prob and prob > 0 else None
    with conn:
        if slip_id:
            conn.execute("UPDATE slips SET name=?, updated_at=?, legs=?, prob=?, need=?, stake=?, odds=?, status='open', "
                         "result=NULL, settled_at=NULL WHERE id=?", (name, now, js, prob, nd, stake, odds, slip_id))
        else:
            slip_id = conn.execute("INSERT INTO slips (name, created_at, updated_at, legs, prob, need, stake, odds) "
                                   "VALUES (?,?,?,?,?,?,?,?)", (name, now, now, js, prob, nd, stake, odds)).lastrowid
    return slip_id


def rows(conn):
    init(conn)
    out = ve._q(conn, "SELECT * FROM slips ORDER BY id DESC").to_dict("records")
    for r in out:
        r["legs"] = json.loads(r["legs"] or "[]")
        r["result"] = json.loads(r["result"]) if r.get("result") else {}
        r["played"] = int(r.get("played") or 0)
    return out


def delete(conn, sid):
    with conn:
        conn.execute("DELETE FROM slips WHERE id=?", (sid,))


def set_played(conn, sid, v):
    with conn:
        conn.execute("UPDATE slips SET played=? WHERE id=?", (int(v), sid))


def set_status(conn, sid, status):
    with conn:
        conn.execute("UPDATE slips SET status=?, settled_at=? WHERE id=?", (status, storage.utcnow(), sid))


def _when(iso):
    t = pd.Timestamp(iso)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert("Europe/Athens").strftime("%d/%m %H:%M")


def as_text(r):
    lines = [r["name"], ""]
    for i, l in enumerate(r["legs"], 1):
        lines.append(f"{i}. {l['home']} - {l['away']} ({_when(l['when'])})")
        lines.append(f"   {ud.MN.get(l['market'], l['market'])}: {l['label']}")
    if r.get("need"):
        lines += ["", f"Αξίζει αν η συνολική απόδοση είναι {r['need']:.2f} ή παραπάνω."]
    return "\n".join(lines)


def _stat_total(conn, eid, market):
    try:
        f = getattr(rc, "_fd_match_id", None) or getattr(ve, "_fd_match_id", None)
        mid = f(conn, eid)
        cols = {c[1].lower(): c[1] for c in conn.execute("PRAGMA table_info(football_matches)")}
        pairs = {"CORNERS": [("hc", "ac"), ("home_corners", "away_corners")],
                 "CARDS": [("hy", "ay"), ("home_yellow", "away_yellow"), ("home_yellows", "away_yellows")]}[market]
        idc = next((cols[c] for c in ("match_id", "id", "fd_match_id") if c in cols), None)
        for h, a in pairs:
            if h in cols and a in cols and idc:
                r = conn.execute(f"SELECT {cols[h]}, {cols[a]} FROM football_matches WHERE {idc}=?", (mid,)).fetchone()
                if r and r[0] is not None and r[1] is not None:
                    return float(r[0]) + float(r[1])
    except Exception:
        pass
    return None


def leg_outcome(conn, l):
    start = pd.Timestamp(l["when"])
    start = start.tz_localize("UTC") if start.tzinfo is None else start
    now = pd.Timestamp.now(tz="UTC")
    if start > now - pd.Timedelta(hours=2, minutes=30):
        return None
    sc = pr._score(conn, l["sport"], l["event_id"])
    if sc is None:
        return "manual" if start < now - pd.Timedelta(days=3) else None
    i, j = float(sc[0]), float(sc[1])
    m = l["market"]
    if m in ("CORNERS", "CARDS"):
        t = _stat_total(conn, l["event_id"], m)
        return "manual" if t is None else bool((t > l["line"]) == (l["sel"] == "O"))
    if m in ("1X2", "ML", "OU", "TOT", "BTTS"):
        return bool(pr._hit(m, l["sel"], l["line"], i, j))
    try:
        return bool(ud._ind(l, np.array(i), np.array(j)))
    except Exception:
        return "manual"


def settle(conn):
    init(conn)
    try:
        oa.link_events(conn)
        rc._link_basket(conn)
    except Exception:
        pass
    n = 0
    for r in rows(conn):
        if r["status"] not in ("open", "check"):
            continue
        res = {l["key"]: leg_outcome(conn, l) for l in r["legs"]}
        vals = list(res.values())
        if any(v is False for v in vals):
            status = "lost"
        elif vals and all(v is True for v in vals):
            status = "won"
        elif vals and all(v is not None for v in vals):
            status = "check"
        else:
            status = "open"
        with conn:
            conn.execute("UPDATE slips SET result=?, status=?, settled_at=? WHERE id=?",
                         (json.dumps(res), status, storage.utcnow() if status != "open" else None, r["id"]))
        n += status != "open"
    return n
