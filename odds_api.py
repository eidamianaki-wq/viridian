"""BETIQ — τρέχουσες αποδόσεις Pinnacle από The Odds API (δωρεάν πλάνο: 500 credits/μήνα).
Χρησιμοποιούνται ΜΟΝΟ ως τιμή αναφοράς (δίκαιη πιθανότητα). Δεν τοποθετούνται στοιχήματα.
Κόστος: 1 credit ανά αγορά ανά πρωτάθλημα (1Χ2 + Over/Under = 2 credits).
Το κλειδί διαβάζεται από τη μεταβλητή ODDS_API_KEY και δεν αποθηκεύεται/καταγράφεται ποτέ.
"""
from __future__ import annotations

import difflib
import os
import re
import unicodedata
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

import storage

BASE = "https://api.the-odds-api.com/v4"
KEY_ENV = "ODDS_API_KEY"
LEAGUES = {"E0": "soccer_epl", "D1": "soccer_germany_bundesliga", "SP1": "soccer_spain_la_liga",
           "I1": "soccer_italy_serie_a", "F1": "soccer_france_ligue_one", "G1": "soccer_greece_super_league"}
MARKETS = "h2h,totals"
MIN_REMAINING = 20

DDL = """
CREATE TABLE IF NOT EXISTS oa_events (
    event_id TEXT PRIMARY KEY, sport_key TEXT, fd_code TEXT, commence_time TEXT,
    home_team TEXT, away_team TEXT, fd_match_id TEXT, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS oa_snapshots (
    event_id TEXT NOT NULL, snapshot_at TEXT NOT NULL, h REAL, d REAL, a REAL,
    tot_line REAL, over REAL, under REAL, PRIMARY KEY (event_id, snapshot_at));
CREATE TABLE IF NOT EXISTS oa_meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS oa_book_snapshots (
    event_id TEXT NOT NULL, bookmaker TEXT NOT NULL, title TEXT, snapshot_at TEXT NOT NULL,
    h REAL, d REAL, a REAL, tot_line REAL, over REAL, under REAL,
    PRIMARY KEY (event_id, bookmaker, snapshot_at));
"""

ALIASES = {"man city": "manchester city", "man united": "manchester united", "nott'm forest": "nottingham forest",
           "wolves": "wolverhampton wanderers", "sheffield utd": "sheffield united", "west brom": "west bromwich albion",
           "newcastle": "newcastle united", "tottenham": "tottenham hotspur", "west ham": "west ham united",
           "brighton": "brighton and hove albion", "leeds": "leeds united", "ath madrid": "atletico madrid",
           "ath bilbao": "athletic bilbao", "sociedad": "real sociedad", "betis": "real betis", "celta": "celta vigo",
           "espanol": "espanyol", "vallecano": "rayo vallecano", "m'gladbach": "borussia monchengladbach",
           "ein frankfurt": "eintracht frankfurt", "fc koln": "koln", "leverkusen": "bayer leverkusen",
           "dortmund": "borussia dortmund", "inter": "inter milan", "paris sg": "paris saint germain",
           "st etienne": "saint etienne", "olympiakos": "olympiakos piraeus", "paok": "paok thessaloniki",
           "aek": "aek athens"}
STOP = {"fc", "afc", "cf", "sc", "ac", "as", "ssc", "sv", "vfb", "vfl", "tsg", "fk", "pae", "gfs", "club", "calcio"}


def _ts(s):
    return pd.Timestamp(s).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ") if s else storage.utcnow()


def _safe(msg, key):
    return msg.replace(key, "***") if key else msg


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = ALIASES.get(s, s)
    return " ".join(w for w in s.split() if w not in STOP)


def _sim(a, b):
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.9
    ta, tb = set(a.split()), set(b.split())
    return max(difflib.SequenceMatcher(None, a, b).ratio(), len(ta & tb) / len(ta | tb))


def parse_odds(events, fd_code, sport, fetched_at):
    ev_rows, sn_rows = [], []
    for e in events:
        ev_rows.append(dict(event_id=e["id"], sport_key=sport, fd_code=fd_code, commence_time=_ts(e["commence_time"]),
                            home_team=e["home_team"], away_team=e["away_team"], fetched_at=fetched_at))
        bk = next((b for b in e.get("bookmakers", []) if b.get("key") == "pinnacle"), None)
        if not bk:
            continue
        s = dict(event_id=e["id"], snapshot_at=_ts(bk.get("last_update")), h=np.nan, d=np.nan, a=np.nan,
                 tot_line=np.nan, over=np.nan, under=np.nan)
        for m in bk.get("markets", []):
            for o in m.get("outcomes", []):
                if m.get("key") == "h2h":
                    k = ("h" if o["name"] == e["home_team"] else "a" if o["name"] == e["away_team"]
                         else "d" if o["name"] == "Draw" else None)
                    if k:
                        s[k] = float(o["price"])
                elif m.get("key") == "totals":
                    s["tot_line"] = float(o.get("point", np.nan))
                    if o["name"] == "Over":
                        s["over"] = float(o["price"])
                    elif o["name"] == "Under":
                        s["under"] = float(o["price"])
        sn_rows.append(s)
    return pd.DataFrame(ev_rows), pd.DataFrame(sn_rows)


def _save_meta(conn, headers):
    vals = {"remaining": headers.get("x-requests-remaining"), "used": headers.get("x-requests-used"),
            "updated_at": storage.utcnow()}
    with conn:
        for k, v in vals.items():
            if v is not None:
                conn.execute("INSERT OR REPLACE INTO oa_meta (key, value) VALUES (?, ?)", (k, str(v)))


def remaining(conn):
    try:
        r = conn.execute("SELECT value FROM oa_meta WHERE key='remaining'").fetchone()
        return int(float(r[0])) if r else None
    except Exception:
        return None


def link_events(conn):
    """Σύνδεση αγώνων The Odds API με football-data.co.uk (ημερομηνία ±1 + ομοιότητα ονομάτων)."""
    ev = storage.read_sql(conn, "SELECT * FROM oa_events WHERE fd_match_id IS NULL")
    taken = set(storage.read_sql(conn, "SELECT fd_match_id FROM oa_events WHERE fd_match_id IS NOT NULL")["fd_match_id"])
    n = 0
    for e in ev.itertuples():
        d0 = pd.Timestamp(e.commence_time).date()
        c = storage.read_sql(conn, "SELECT match_id, home_team, away_team FROM football_matches WHERE "
                                   "competition_code=? AND match_date BETWEEN ? AND ?",
                             (e.fd_code, (d0 - timedelta(days=1)).isoformat(), (d0 + timedelta(days=1)).isoformat()))
        c = c[~c["match_id"].isin(taken)]
        if c.empty:
            continue
        sc = np.array([_sim(e.home_team, h) + _sim(e.away_team, a) for h, a in zip(c["home_team"], c["away_team"])])
        order = np.argsort(sc)[::-1]
        best = sc[order[0]]
        second = sc[order[1]] if len(sc) > 1 else 0.0
        if best >= 1.5 and best - second >= 0.3:
            mid = c["match_id"].iloc[order[0]]
            with conn:
                conn.execute("UPDATE oa_events SET fd_match_id=? WHERE event_id=?", (mid, e.event_id))
            taken.add(mid)
            n += 1
    return n


PREFERRED = ["Betano", "Betsson", "Unibet (UK)", "William Hill", "Betway", "888sport", "Bet Victor",
             "Betclic", "Tipico"]


def parse_books(events):
    rows = []
    for e in events:
        for bk in e.get("bookmakers", []):
            if bk.get("key") == "pinnacle":
                continue
            s = dict(event_id=e["id"], bookmaker=bk["key"], title=bk.get("title"), snapshot_at=_ts(bk.get("last_update")),
                     h=np.nan, d=np.nan, a=np.nan, tot_line=np.nan, over=np.nan, under=np.nan)
            for m in bk.get("markets", []):
                for o in m.get("outcomes", []):
                    if m.get("key") == "h2h":
                        k = ("h" if o["name"] == e["home_team"] else "a" if o["name"] == e["away_team"]
                             else "d" if o["name"] == "Draw" else None)
                        if k:
                            s[k] = float(o["price"])
                    elif m.get("key") == "totals":
                        s["tot_line"] = float(o.get("point", np.nan))
                        if o["name"] == "Over":
                            s["over"] = float(o["price"])
                        elif o["name"] == "Under":
                            s["under"] = float(o["price"])
            rows.append(s)
    return pd.DataFrame(rows)


def books(conn, key):
    """Pinnacle + έως 9 ακόμα bookmakers (με Betano). Έως 10 bookmakers κοστίζουν όσο ένας."""
    r = conn.execute("SELECT value FROM oa_meta WHERE key='books'").fetchone()
    if r and r[0]:
        return r[0]
    resp = requests.get(f"{BASE}/sports/soccer_epl/odds", timeout=30,
                        params=dict(apiKey=key, regions="uk,eu", markets="h2h", oddsFormat="decimal"))
    _save_meta(conn, resp.headers)
    resp.raise_for_status()
    found = {bk["title"]: bk["key"] for e in resp.json() for bk in e.get("bookmakers", [])}
    keys = ["pinnacle"]
    for want in PREFERRED:
        for title, k in found.items():
            if want.lower() in title.lower() and k not in keys:
                keys.append(k)
                break
        if len(keys) >= 10:
            break
    with conn:
        conn.execute("INSERT OR REPLACE INTO oa_meta (key, value) VALUES ('books', ?)", (",".join(keys),))
    return ",".join(keys)


def refresh(conn, key=None, leagues=None, min_remaining=MIN_REMAINING):
    key = (key or os.getenv(KEY_ENV) or "").strip()
    with conn:
        conn.executescript(DDL)
    if not key:
        storage.finish_run(conn, storage.start_run(conn, "odds_api", "all"), "skipped", message="Χωρίς ODDS_API_KEY")
        return []
    try:
        bm = books(conn, key)
    except Exception:
        bm = "pinnacle"
    out = []
    for code in leagues or list(LEAGUES):
        rem = remaining(conn)
        if rem is not None and rem < min_remaining:
            storage.finish_run(conn, storage.start_run(conn, "odds_api", code), "skipped",
                               message=f"Λίγα credits ({rem}) — παράλειψη")
            out.append((code, f"παράλειψη: λίγα credits ({rem})"))
            continue
        run = storage.start_run(conn, "odds_api", code)
        try:
            r = requests.get(f"{BASE}/sports/{LEAGUES[code]}/odds", timeout=30,
                             params=dict(apiKey=key, markets=MARKETS, bookmakers=bm, oddsFormat="decimal", dateFormat="iso"))
            _save_meta(conn, r.headers)
            r.raise_for_status()
            js = r.json()
            ev, sn = parse_odds(js, code, LEAGUES[code], storage.utcnow())
            storage.upsert(conn, "oa_events", ev, ["event_id"])
            new = storage.upsert(conn, "oa_snapshots", sn, ["event_id", "snapshot_at"])
            storage.upsert(conn, "oa_book_snapshots", parse_books(js), ["event_id", "bookmaker", "snapshot_at"])
            msg = f"αγώνες={len(ev)}, με Pinnacle={len(sn)}, νέα snapshots={new}, credits={r.headers.get('x-requests-remaining')}"
            storage.finish_run(conn, run, "ok", rows_fetched=len(ev), rows_written=len(sn), rows_new=new, message=msg)
            out.append((code, msg))
        except Exception as e:
            msg = _safe(f"{type(e).__name__}: {str(e)[:300]}", key)
            storage.finish_run(conn, run, "error", message=msg)
            out.append((code, f"σφάλμα: {msg}"))
    link_events(conn)
    return out


def board(conn, upcoming_only=True):
    """Τελευταία τιμή Pinnacle ανά αγώνα, με δίκαιες πιθανότητες/αποδόσεις (power de-vig)."""
    import value_engine as ve
    df = storage.read_sql(conn, """
        SELECT e.event_id, e.fd_code, e.commence_time, e.home_team, e.away_team, e.fd_match_id,
               s.snapshot_at, s.h, s.d, s.a, s.tot_line, s.over, s.under
        FROM oa_events e JOIN oa_snapshots s ON s.event_id = e.event_id
        WHERE s.snapshot_at = (SELECT MAX(snapshot_at) FROM oa_snapshots WHERE event_id = e.event_id)""")
    if df.empty:
        return df
    if upcoming_only:
        df = df[df["commence_time"] >= storage.utcnow()]
    for i, r in df.iterrows():
        p = ve.devig_power([r["h"], r["d"], r["a"]])
        if p is not None:
            df.loc[i, ["p_h", "p_d", "p_a"]] = p
        q = ve.devig_power([r["over"], r["under"]])
        if q is not None:
            df.loc[i, ["p_over", "p_under"]] = q
    return df.sort_values("commence_time").reset_index(drop=True)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    conn = storage.connect()
    for code, msg in refresh(conn):
        print(f"{code:4s} {msg}")
    print(f"Αντιστοιχισμένοι με football-data: "
          f"{conn.execute('SELECT COUNT(*) FROM oa_events WHERE fd_match_id IS NOT NULL').fetchone()[0]}"
          f" / {conn.execute('SELECT COUNT(*) FROM oa_events').fetchone()[0]}")
    b = board(conn)
    if b.empty:
        print("Καμία τρέχουσα τιμή.")
        return
    b["ώρα (Αθήνα)"] = pd.to_datetime(b["commence_time"]).dt.tz_convert("Europe/Athens").dt.strftime("%a %d/%m %H:%M")
    b["αγώνας"] = (b["home_team"] + " - " + b["away_team"]).str[:42]
    b["fair 1/X/2"] = [f"{1/x:.2f} / {1/y:.2f} / {1/z:.2f}" if pd.notna(x) else "—" for x, y, z in zip(b["p_h"], b["p_d"], b["p_a"])]
    b["fair O/U"] = [f"{l:g}: {1/o:.2f} / {1/u:.2f}" if pd.notna(o) else "—" for l, o, u in zip(b["tot_line"], b["p_over"], b["p_under"])]
    b["τιμή από"] = pd.to_datetime(b["snapshot_at"]).dt.tz_convert("Europe/Athens").dt.strftime("%d/%m %H:%M")
    print(b[["ώρα (Αθήνα)", "fd_code", "αγώνας", "h", "d", "a", "fair 1/X/2", "fair O/U", "τιμή από"]].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
