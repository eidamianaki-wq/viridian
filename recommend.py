"""BETIQ — αυτόματες προτάσεις: ευκαιρίες, «κοντά σε ευκαιρία», παρολί. Καταγραφή και εκκαθάριση αυτόματα.
Σωστή τιμή = Pinnacle χωρίς γκανιότα (power). Stoiximan = τιμές Betano (ίδια εταιρεία).
Novibet δεν υπάρχει στα δεδομένα: δίνεται η ελάχιστη απόδοση που πρέπει να έχει.
Παρολί: σκέλη με τη μικρότερη προμήθεια της Stoiximan· πιθανότητα και μέσος όρος εμφανίζονται ειλικρινά.
"""
import os

import numpy as np
import pandas as pd
import requests

import odds_api as oa
import storage
import value_engine as ve

COMPS = {   # σειρά = δημοφιλία
    "EL": ("basketball_euroleague", "EuroLeague (μπάσκετ)", "h2h,totals"),
    "G1": ("soccer_greece_super_league", "Super League Ελλάδας", "h2h,totals"),
    "UCL": ("soccer_uefa_champs_league", "Champions League", "h2h,totals"),
    "UEL": ("soccer_uefa_europa_league", "Europa League", "h2h,totals"),
    "UECL": ("soccer_uefa_europa_conference_league", "Conference League", "h2h,totals"),
    "SP1": ("soccer_spain_la_liga", "La Liga", "h2h,totals"),
    "I1": ("soccer_italy_serie_a", "Serie A", "h2h,totals"),
    "E0": ("soccer_epl", "Premier League", "h2h,totals"),
    "D1": ("soccer_germany_bundesliga", "Bundesliga", "h2h,totals"),
    "F1": ("soccer_france_ligue_one", "Ligue 1", "h2h,totals"),
}
POP = {c: i for i, c in enumerate(COMPS)}
NAMES = {c: v[1] for c, v in COMPS.items()}
BASKET = {"EL"}
EDGE = ve.MIN_EDGE["market_ref_pinnacle"]
PARLAY_MIN, PARLAY_MAX = 1.25, 3.5
PROFILES = [("safe", "🟢 Πιο σίγουρο", 2.0), ("mid", "🟡 Μεσαίο", 5.0), ("big", "🔴 Μεγάλο (€5 → περίπου €200)", 40.0)]

DDL = """
CREATE TABLE IF NOT EXISTS rec_log (
    rec_key TEXT PRIMARY KEY, kind TEXT, first_seen TEXT, event_id TEXT, commence_time TEXT, league TEXT,
    match TEXT, market TEXT, selection TEXT, line REAL, label TEXT, odds REAL, fair REAL, p REAL,
    status TEXT DEFAULT 'open', ret REAL, clv REAL, settled_at TEXT);
CREATE TABLE IF NOT EXISTS oa_scores (event_id TEXT PRIMARY KEY, home_score REAL, away_score REAL,
    completed INTEGER, updated_at TEXT);
CREATE TABLE IF NOT EXISTS parlay_log (parlay_key TEXT PRIMARY KEY, profile TEXT, first_seen TEXT, odds REAL,
    p REAL, n_legs INTEGER, status TEXT DEFAULT 'open', ret REAL, settled_at TEXT);
CREATE TABLE IF NOT EXISTS parlay_legs (parlay_key TEXT, event_id TEXT, market TEXT, selection TEXT, line REAL,
    odds REAL, label TEXT, match TEXT, PRIMARY KEY (parlay_key, event_id));
"""
LATEST_PIN = """SELECT e.event_id, e.fd_code, e.commence_time, e.home_team, e.away_team, s.snapshot_at,
    s.h, s.d, s.a, s.tot_line, s.over, s.under FROM oa_events e JOIN oa_snapshots s ON s.event_id = e.event_id
    WHERE s.snapshot_at = (SELECT MAX(snapshot_at) FROM oa_snapshots WHERE event_id = e.event_id)
    AND e.commence_time > ? AND e.commence_time <= ?"""
LATEST_BOOKS = """SELECT b.* FROM oa_book_snapshots b WHERE b.snapshot_at = (SELECT MAX(snapshot_at)
    FROM oa_book_snapshots x WHERE x.event_id = b.event_id AND x.bookmaker = b.bookmaker)"""


def iso(ts):
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _age_h(ts):
    return max(0.0, (pd.Timestamp.now(tz="UTC") - pd.Timestamp(ts)).total_seconds() / 3600)


def _init(conn):
    with conn:
        conn.executescript(oa.DDL)
        conn.executescript(DDL)


def _link_basket(conn):
    try:
        import basket_info as bi
        bi.link_all(conn)
    except Exception:
        pass


def refresh_all(conn, key=None, days=3):
    """Δωρεάν έλεγχος ποιες διοργανώσεις έχουν αγώνες · credits μόνο για αυτές."""
    key = (key or os.getenv(oa.KEY_ENV) or "").strip()
    _init(conn)
    if not key:
        return [("—", "χωρίς κλειδί The Odds API")]
    try:
        bm = oa.books(conn, key)
    except Exception:
        bm = "pinnacle"
    now = pd.Timestamp.now(tz="UTC")
    lo, hi = iso(now), iso(now + pd.Timedelta(days=days))
    out = []
    for code, (sport, title, markets) in COMPS.items():
        rem = oa.remaining(conn)
        if rem is not None and rem < oa.MIN_REMAINING:
            out.append((title, f"παράλειψη: λίγα credits ({rem})"))
            continue
        try:
            evs = requests.get(f"{oa.BASE}/sports/{sport}/events", params={"apiKey": key}, timeout=30)
            if not evs.ok:
                out.append((title, f"μη διαθέσιμο ({evs.status_code})"))
                continue
            if not any(lo < e["commence_time"] <= hi for e in evs.json()):
                out.append((title, f"κανένας αγώνας τις επόμενες {days} ημέρες"))
                continue
            r = requests.get(f"{oa.BASE}/sports/{sport}/odds", timeout=30, params=dict(
                apiKey=key, markets=markets, bookmakers=bm, oddsFormat="decimal", dateFormat="iso"))
            oa._save_meta(conn, r.headers)
            r.raise_for_status()
            js = r.json()
            ev, sn = oa.parse_odds(js, code, sport, storage.utcnow())
            storage.upsert(conn, "oa_events", ev, ["event_id"])
            storage.upsert(conn, "oa_snapshots", sn, ["event_id", "snapshot_at"])
            storage.upsert(conn, "oa_book_snapshots", oa.parse_books(js), ["event_id", "bookmaker", "snapshot_at"])
            out.append((title, f"{len(ev)} αγώνες · credits: {r.headers.get('x-requests-remaining')}"))
        except Exception as e:
            out.append((title, oa._safe(f"σφάλμα {type(e).__name__}: {e}", key)[:200]))
    oa.link_events(conn)
    _link_basket(conn)
    fetch_scores(conn, key)
    return out


def fetch_scores(conn, key=None):
    """Αποτελέσματα για αγώνες χωρίς football-data (EuroLeague, κύπελλα) — μόνο όταν χρειάζονται (2 credits/διοργάνωση)."""
    key = (key or os.getenv(oa.KEY_ENV) or "").strip()
    if not key:
        return 0
    now = pd.Timestamp.now(tz="UTC")
    sports = ve._q(conn, """SELECT DISTINCT e.sport_key FROM oa_events e
        WHERE e.commence_time < ? AND e.commence_time > ? AND e.fd_match_id IS NULL
        AND e.event_id NOT IN (SELECT event_id FROM oa_scores WHERE completed = 1)
        AND (e.event_id IN (SELECT event_id FROM rec_log WHERE status = 'open')
             OR e.event_id IN (SELECT l.event_id FROM parlay_legs l JOIN parlay_log p USING (parlay_key) WHERE p.status = 'open'))""",
                   (iso(now - pd.Timedelta(hours=3)), iso(now - pd.Timedelta(days=3))))
    n = 0
    for sport in sports.get("sport_key", []):
        try:
            r = requests.get(f"{oa.BASE}/sports/{sport}/scores", params={"apiKey": key, "daysFrom": 3}, timeout=30)
            oa._save_meta(conn, r.headers)
            r.raise_for_status()
            rows = []
            for e in r.json():
                if not e.get("completed") or not e.get("scores"):
                    continue
                sc = {s["name"]: float(s["score"]) for s in e["scores"]}
                if e["home_team"] in sc and e["away_team"] in sc:
                    rows.append(dict(event_id=e["id"], home_score=sc[e["home_team"]], away_score=sc[e["away_team"]],
                                     completed=1, updated_at=storage.utcnow()))
            n += storage.upsert(conn, "oa_scores", pd.DataFrame(rows), ["event_id"])
        except Exception:
            continue
    return n


from scipy.stats import poisson as _pois


def _p_over_eff(lam, L):
    """Πιθανότητα «Πάνω» όπως την τιμολογεί η αγορά (με επιστροφή σε ακέραιες/ασιατικές γραμμές)."""
    def part(x):
        if abs(x - round(x)) < 1e-9:
            k = int(round(x))
            return 1 - _pois.cdf(k, lam), _pois.pmf(k, lam)
        return 1 - _pois.cdf(int(np.floor(x)), lam), 0.0
    parts = [L - 0.25, L + 0.25] if round(abs(L) * 4) % 2 == 1 else [L]
    pw = float(np.mean([part(x)[0] for x in parts]))
    pp = float(np.mean([part(x)[1] for x in parts]))
    return pw / (1 - pp) if pp < 1 else np.nan


def lam_from_main(L, p_over):
    """Αναμενόμενα γκολ που αντιστοιχούν στην τιμή της αγοράς για την κύρια γραμμή (Poisson)."""
    lo, hi = 0.05, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _p_over_eff(mid, L) < p_over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def selections(conn, days=3):
    now = pd.Timestamp.now(tz="UTC")
    ev = ve._q(conn, LATEST_PIN, (iso(now), iso(now + pd.Timedelta(days=days))))
    if ev.empty:
        return pd.DataFrame()
    ev = ev[ev["snapshot_at"].map(_age_h) <= ve.REF_MAX_AGE_H]
    bks = ve._q(conn, LATEST_BOOKS)
    if not bks.empty:
        bks = bks[bks["snapshot_at"].map(_age_h) <= ve.REF_MAX_AGE_H]
    rows = []
    for r in ev.itertuples():
        basket = r.fd_code in BASKET
        unit = "πόντους" if basket else "γκολ"
        sels = []
        if pd.isna(r.d):
            p = ve.devig_power([r.h, r.a])
            if p is not None:
                sels = [("ML", "H", 0.0, f"Νίκη {r.home_team}", p[0], "h"), ("ML", "A", 0.0, f"Νίκη {r.away_team}", p[1], "a")]
        else:
            p = ve.devig_power([r.h, r.d, r.a])
            if p is not None:
                sels = [("1X2", "H", 0.0, f"Νίκη {r.home_team}", p[0], "h"), ("1X2", "D", 0.0, "Ισοπαλία", p[1], "d"),
                        ("1X2", "A", 0.0, f"Νίκη {r.away_team}", p[2], "a")]
        if pd.notna(r.tot_line) and pd.notna(r.over) and pd.notna(r.under):
            q = ve.devig_power([r.over, r.under])
            Lm = float(r.tot_line)
            if q is not None and basket and Lm % 1 == 0.5:
                sels += [("OU", "O", Lm, f"Πάνω από {Lm:g} {unit}", q[0], "over"),
                         ("OU", "U", Lm, f"Κάτω από {Lm:g} {unit}", q[1], "under")]
            elif q is not None and not basket:
                lam = lam_from_main(Lm, float(q[0]))
                for L in sorted({1.5, 2.5, 3.5} | ({Lm} if Lm % 1 == 0.5 else set())):
                    po = float(q[0]) if abs(L - Lm) < 1e-9 else float(1 - _pois.cdf(int(np.floor(L)), lam))
                    sels += [("OU", "O", L, f"Πάνω από {L:g} γκολ", po, "over"),
                             ("OU", "U", L, f"Κάτω από {L:g} γκολ", 1 - po, "under")]
        be = bks[bks["event_id"] == r.event_id] if not bks.empty else bks
        for market, sel, line, label, pr, col in sels:
            if not pr > 0:
                continue
            fair = 1 / pr
            cand = be if (be.empty or market != "OU") else be[(be["tot_line"] - line).abs() < 1e-9]
            prices = cand.dropna(subset=[col]) if not cand.empty else cand
            betano = best = np.nan
            best_book = ""
            if not prices.empty:
                isb = prices["bookmaker"].str.contains("betano", case=False)
                if isb.any():
                    betano = float(prices.loc[isb, col].iloc[0])
                soft = prices[~isb]
                if not soft.empty:
                    bi = soft[col].idxmax()
                    best, best_book = float(soft.at[bi, col]), soft.at[bi, "title"]
            rows.append(dict(event_id=r.event_id, commence_time=r.commence_time, league=r.fd_code,
                             pop=POP.get(r.fd_code, 99), match=f"{r.home_team} - {r.away_team}", market=market, sel=sel,
                             line=line, label=label, p=float(pr), fair=fair,
                             need=float(np.ceil(fair * (1 + EDGE) * 100) / 100), betano=betano, best=best, best_book=best_book))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["edge_b"] = df["betano"] * df["p"] - 1
    df["edge_best"] = df["best"] * df["p"] - 1
    return df.sort_values(["pop", "commence_time"]).reset_index(drop=True)


def opportunities(df):
    if df.empty:
        return df, df, df
    stx = df[(df["betano"] >= df["need"]) & (df["betano"] <= ve.MAX_ODDS)]
    nov = df[(df["best"] >= df["need"]) & (df["best"] <= ve.MAX_ODDS)]
    top = df[["betano", "best"]].max(axis=1)
    m = (~df.index.isin(stx.index)) & (~df.index.isin(nov.index)) & (df["fair"] <= ve.MAX_ODDS) & (top >= df["fair"] * 0.985)
    near = df[m].assign(top=top[m]).head(15)
    return stx, nov, near


def parlay_candidates(df):
    if df.empty:
        return df
    c = df[df["betano"].between(PARLAY_MIN, PARLAY_MAX)]
    return c.sort_values("edge_b", ascending=False).drop_duplicates("event_id").reset_index(drop=True)


def build_parlay(cands, target, min_legs=2, slack=1.25):
    """Όλοι οι συνδυασμοί 2–4 επιλογών (ένα ανά αγώνα). Κρατιέται ο συνδυασμός με τον καλύτερο μέσο όρο
    ανάμεσα σε όσους δίνουν απόδοση από target έως target×1.25· αλλιώς ο πιο κοντινός πάνω από τον στόχο.
    Για πολύ μεγάλους στόχους: έως 6 επιλογές από τις 15 με τη μικρότερη προμήθεια."""
    from itertools import combinations
    if cands is None or len(cands) < min_legs:
        return None
    c = cands.reset_index(drop=True)
    max_legs = 4
    if target > PARLAY_MAX ** 4:
        c = c.sort_values("edge_b", ascending=False).head(15).reset_index(drop=True)
        max_legs = 6
    lo, lp = np.log(c["betano"].to_numpy(float)), np.log(c["p"].to_numpy(float))
    lt, ls = np.log(target), np.log(target * slack)
    best = fallback = None
    for k in range(min_legs, max_legs + 1):
        if k > len(c):
            break
        idx = np.array(list(combinations(range(len(c)), k)))
        so, sp = lo[idx].sum(1), lp[idx].sum(1)
        ev = np.exp(sp + so) - 1
        ok = (so >= lt) & (so <= ls)
        if ok.any():
            j = np.flatnonzero(ok)[np.argmax(ev[ok])]
            if best is None or ev[j] > best[0]:
                best = (ev[j], idx[j])
        over = so >= lt
        if over.any():
            j = np.flatnonzero(over)[np.argmin(so[over])]
            if fallback is None or so[j] < fallback[0]:
                fallback = (so[j], idx[j])
    pick = best[1] if best is not None else (fallback[1] if fallback is not None else None)
    if pick is None:
        return None
    legs = c.loc[list(pick)]
    o, pr = float(np.prod(legs["betano"])), float(np.prod(legs["p"]))
    return dict(legs=legs.sort_values(["pop", "commence_time"]), odds=o, p=pr, ev=pr * o - 1)


def log_current(conn):
    _init(conn)
    df = selections(conn)
    stx, nov, _ = opportunities(df)
    now, n = storage.utcnow(), 0
    for kind, d, col in (("stoiximan", stx, "betano"), ("novibet", nov, "need")):
        for r in d.itertuples():
            cur = conn.execute(
                "INSERT OR IGNORE INTO rec_log (rec_key, kind, first_seen, event_id, commence_time, league, match, market, "
                "selection, line, label, odds, fair, p, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open')",
                (f"{kind}|{r.event_id}|{r.market}|{r.sel}|{r.line:g}", kind, now, r.event_id, r.commence_time, r.league,
                 r.match, r.market, r.sel, float(r.line), r.label, float(getattr(r, col)), float(r.fair), float(r.p)))
            n += cur.rowcount
    cands = parlay_candidates(df)
    day = pd.Timestamp.now(tz="Europe/Athens").strftime("%Y-%m-%d")
    for key, _, target in PROFILES:
        pl = build_parlay(cands, target) if len(cands) >= 2 else None
        if pl is None:
            continue
        pk = f"{key}|{day}"
        cur = conn.execute("INSERT OR IGNORE INTO parlay_log (parlay_key, profile, first_seen, odds, p, n_legs, status) "
                           "VALUES (?,?,?,?,?,?,'open')", (pk, key, now, pl["odds"], pl["p"], len(pl["legs"])))
        if cur.rowcount:
            conn.executemany("INSERT OR IGNORE INTO parlay_legs VALUES (?,?,?,?,?,?,?,?)",
                             [(pk, l.event_id, l.market, l.sel, float(l.line), float(l.betano), l.label, l.match)
                              for l in pl["legs"].itertuples()])
    conn.commit()
    return n


def score(conn, event_id):
    mid = ve._fd_match_id(conn, event_id)
    if mid != event_id:
        m = ve._q(conn, "SELECT home_goals, away_goals FROM football_matches WHERE match_id=? AND status='played'", (mid,))
        if not m.empty:
            return float(m.iloc[0, 0]), float(m.iloc[0, 1])
        b = ve._q(conn, "SELECT home_score, away_score FROM basket_games WHERE game_id=? AND played=1", (mid,))
        if not b.empty:
            return float(b.iloc[0, 0]), float(b.iloc[0, 1])
    s = ve._q(conn, "SELECT home_score, away_score FROM oa_scores WHERE event_id=? AND completed=1", (event_id,))
    return (float(s.iloc[0, 0]), float(s.iloc[0, 1])) if not s.empty else None


def leg_result(conn, event_id, market, sel, line, odds):
    sc = score(conn, event_id)
    if sc is None:
        return None
    hs, as_ = sc
    if market == "1X2":
        res = "H" if hs > as_ else "D" if hs == as_ else "A"
        return odds if sel == res else 0.0
    if market == "ML":
        return odds if (hs > as_) == (sel == "H") else 0.0
    if market == "OU":
        tot = hs + as_
        if abs(tot - line) < 1e-9:
            return 1.0
        return odds if (tot > line) == (sel == "O") else 0.0
    return None


def settle(conn):
    import bankroll as bk
    _init(conn)
    oa.link_events(conn)
    _link_basket(conn)
    now = iso(pd.Timestamp.now(tz="UTC"))
    n = 0
    for x in ve._q(conn, "SELECT * FROM rec_log WHERE status='open' AND commence_time < ?", (now,)).to_dict("records"):
        f = leg_result(conn, x["event_id"], x["market"], x["selection"], x["line"], x["odds"])
        if f is None:
            continue
        clv = None
        if x["league"] not in BASKET:
            try:
                clv = bk.closing_clv(dict(sport="football", event_id=x["event_id"], market=x["market"],
                                          selection=x["selection"], line=x["line"], odds=x["odds"]), conn)
            except Exception:
                clv = None
        status = "lost" if f == 0 else "void" if abs(f - 1) < 1e-9 else "won"
        with conn:
            conn.execute("UPDATE rec_log SET status=?, ret=?, clv=?, settled_at=? WHERE rec_key=?",
                         (status, f, clv, storage.utcnow(), x["rec_key"]))
        n += 1
    for pk in ve._q(conn, "SELECT parlay_key FROM parlay_log WHERE status='open'").get("parlay_key", []):
        legs = ve._q(conn, "SELECT * FROM parlay_legs WHERE parlay_key=?", (pk,))
        fs = [leg_result(conn, l.event_id, l.market, l.selection, l.line, l.odds) for l in legs.itertuples()]
        if any(f == 0 for f in fs if f is not None):
            ret = 0.0
        elif any(f is None for f in fs) or not fs:
            continue
        else:
            ret = float(np.prod(fs))
        with conn:
            conn.execute("UPDATE parlay_log SET status=?, ret=?, settled_at=? WHERE parlay_key=?",
                         ("won" if ret > 1 else "void" if abs(ret - 1) < 1e-9 else "lost", ret, storage.utcnow(), pk))
        n += 1
    return n


def summary(conn):
    _init(conn)
    r = ve._q(conn, "SELECT * FROM rec_log ORDER BY commence_time DESC")
    pl = ve._q(conn, "SELECT * FROM parlay_log ORDER BY first_seen DESC")
    out = {}
    for kind, d in [(k, r[r["kind"] == k]) for k in ("stoiximan", "novibet")] + [(k, pl[pl["profile"] == k]) for k, _, _ in PROFILES]:
        s = d[d["status"] != "open"]
        out[kind] = dict(total=len(d), settled=len(s), profit=float((s["ret"] - 1).sum()) if len(s) else 0.0,
                         win=float((s["status"] == "won").mean()) if len(s) else np.nan,
                         clv=float(s["clv"].mean()) if "clv" in s and s["clv"].notna().any() else np.nan,
                         n_clv=int(s["clv"].notna().sum()) if "clv" in s else 0)
    return out, r, pl


def main():
    pd.set_option("display.width", 250)
    conn = storage.connect()
    for title, msg in refresh_all(conn):
        print(f"{title:28s} {msg}")
    print("Νέες προτάσεις:", log_current(conn), "· εκκαθαρίστηκαν:", settle(conn))
    df = selections(conn)
    stx, nov, near = opportunities(df)
    print(f"\nΕπιλογές με σωστή τιμή: {len(df)} · Stoiximan ευκαιρίες: {len(stx)} · Novibet: {len(nov)} · κοντά: {len(near)}")
    for name, d in (("STOIXIMAN", stx), ("NOVIBET", nov), ("ΚΟΝΤΑ ΣΕ ΕΥΚΑΙΡΙΑ", near)):
        if not d.empty:
            print(f"\n{name}:\n" + d[["league", "match", "label", "fair", "need", "betano", "best"]].round(2).head(10).to_string(index=False))
    cands = parlay_candidates(df)
    for key, title, target in PROFILES:
        pl = build_parlay(cands, target) if len(cands) >= 2 else None
        if pl:
            print(f"\n{title}: απόδοση {pl['odds']:.2f}, πιθανότητα {pl['p']:.1%}, μέσος όρος {pl['ev']:+.1%}")
            print(pl["legs"][["league", "match", "label", "betano"]].to_string(index=False))


if __name__ == "__main__":
    main()
