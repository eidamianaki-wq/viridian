"""BETIQ — δεδομένα για την εμφάνιση: επιλογές ανά αγώνα, περισσότερα πρωταθλήματα (football-data, δωρεάν),
ευκαιρίες, έτοιμα δελτία, «φτιάξε μου παρολί», πιθανότητα δελτίου."""
import functools, hashlib, itertools, math, pathlib, re, time, unicodedata
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson

import builder as bl
import config
import count_models as cm
import predictions as pr
import recommend as rc
import storage
import value_engine as ve

if not hasattr(cm.fit, "cache_info"):
    cm.fit = functools.lru_cache(maxsize=128)(cm.fit)

MARGIN, MAX_ODDS, NEAR, BANKROLL, EST_MARGIN = 1.02, 5.0, 0.985, 50.0, 1.06
UA = {"User-Agent": "BETIQ-personal/1.0 (personal, non-commercial)"}
MN = {"1X2": "Τελικό αποτέλεσμα", "DC": "Διπλή ευκαιρία", "OU": "Γκολ Over/Under", "BTTS": "Goal/No Goal",
      "TGH": "Γκολ γηπεδούχου", "TGA": "Γκολ φιλοξενούμενου", "CS": "Σωστό σκορ", "CORNERS": "Κόρνερ Over/Under",
      "CARDS": "Κάρτες Over/Under", "ML": "Νικητής (με παράταση)", "TOT": "Σύνολο πόντων Over/Under"}
GOAL = {"1X2", "DC", "OU", "BTTS", "CS", "TGH", "TGA"}
ALL_GROUPS = ["Τελικό αποτέλεσμα", "Διπλή ευκαιρία", "Γκολ", "Goal-Goal", "Γκολ ανά ομάδα", "Σωστό σκορ", "Κόρνερ",
              "Κάρτες", "Νικητής", "Πόντοι"]
FD_NAMES = {"E1": "Championship (Αγγλία)", "N1": "Eredivisie (Ολλανδία)", "P1": "Primeira Liga (Πορτογαλία)",
            "T1": "Süper Lig (Τουρκία)", "B1": "Pro League (Βέλγιο)", "SC0": "Premiership (Σκωτία)",
            "D2": "2. Bundesliga (Γερμανία)", "I2": "Serie B (Ιταλία)", "SP2": "LaLiga 2 (Ισπανία)",
            "F2": "Ligue 2 (Γαλλία)", "E2": "League One (Αγγλία)", "E3": "League Two (Αγγλία)",
            "EC": "National League (Αγγλία)", "SC1": "Championship (Σκωτία)", "SC2": "League One (Σκωτία)",
            "SC3": "League Two (Σκωτία)", "G1": "Super League (Ελλάδα)", "SP1": "La Liga", "I1": "Serie A",
            "E0": "Premier League", "D1": "Bundesliga", "F1": "Ligue 1"}
FD_ORDER = ["E1", "N1", "P1", "T1", "B1", "SC0", "D2", "I2", "SP2", "F2", "E2", "E3", "EC", "SC1", "SC2", "SC3"]
FD_DDL = "CREATE TABLE IF NOT EXISTS fd_events (event_id TEXT PRIMARY KEY, div TEXT, date TEXT, home TEXT, away TEXT, commence TEXT)"
MATS = {}


def comp_name(code):
    return rc.NAMES.get(code) or config.EL_COMPETITIONS.get(code) or FD_NAMES.get(code, code)


def comp_rank(code):
    if code == "E":
        return 0
    if code in rc.POP:
        return rc.POP[code]
    if code in FD_ORDER:
        return 100 + FD_ORDER.index(code)
    return 300


def need(p):
    return math.ceil(100.0 / p * MARGIN - 1e-9) / 100 if p > 0 else float("inf")


def difficulty(P):
    for th, t, c in ((.5, "🟢 Εύκολο", "green"), (.25, "🟡 Μέτριο", "yellow"), (.08, "🟠 Δύσκολο", "orange"),
                     (.02, "🔴 Πολύ δύσκολο", "red")):
        if P >= th:
            return t, c
    return "⚫ Σχεδόν απίθανο", "black"


def _leg(e, m, s, L=0.0):
    return {**e, "market": m, "sel": s, "line": L, "player_id": None, "player_name": None, "stat": None}


def _o(e, group, market, sel, line, label, p, src, betano=None, avg=None):
    p = float(min(max(p, 1e-6), 1 - 1e-6))
    b = float(betano) if betano else None
    a = float(avg) if avg else None
    o = dict(key=f"{e['event_id']}|{market}|{sel}|{float(line):g}", event_id=str(e["event_id"]), sport=e["sport"],
             code=e["code"], home=e["home"], away=e["away"], match=e["match"], when=str(e["sort"]), group=group,
             market=market, sel=sel, line=float(line), label=label, p=p, src=src, betano=b, avg=a, price=b or a,
             need=need(p))
    o["kind"] = (("go" if b >= o["need"] else "near" if b >= NEAR / p else "")
                 if b and src == "αγορά" and 1 / p <= MAX_ODDS else "")
    return o


def _ind(l, I, J):
    m, s, L = l["market"], l["sel"], l["line"]
    if m == "1X2":
        return {"H": I > J, "D": I == J, "A": I < J}[s]
    if m == "DC":
        return {"1X": I >= J, "X2": I <= J, "12": I != J}[s]
    if m == "OU":
        return (I + J > L) if s == "O" else (I + J < L)
    if m == "BTTS":
        both = (I > 0) & (J > 0)
        return both if s == "Y" else ~both
    if m == "CS":
        i, j = map(int, s.split("-"))
        return (I == i) & (J == j)
    if m == "TGH":
        return (I > L) if s == "O" else (I < L)
    if m == "TGA":
        return (J > L) if s == "O" else (J < L)
    raise ValueError(m)


def _matrix(conn, e):
    if str(e["event_id"]) in MATS:
        return MATS[str(e["event_id"])]
    mt = bl._matrix(conn, _leg(e, "1X2", "H"))
    if mt is None:
        return None
    M = np.asarray(mt[0], float)
    return M / M.sum()


def _mat_markets(e, M, out, info):
    I, J = np.indices(M.shape)
    pb = float(M[(I > 0) & (J > 0)].sum())
    out += [_o(e, "Goal-Goal", "BTTS", "Y", 0, "Ναι, σκοράρουν και οι δύο", pb, "μοντέλο"),
            _o(e, "Goal-Goal", "BTTS", "N", 0, "Όχι, δεν σκοράρουν και οι δύο", 1 - pb, "μοντέλο")]
    info["text"].append(f"Σκοράρουν και οι δύο: **{'ναι' if pb >= .5 else 'όχι'}** ({max(pb, 1 - pb):.0%})")
    for m, team, A in (("TGH", e["home"], I), ("TGA", e["away"], J)):
        for L in (0.5, 1.5):
            po = float(M[A > L].sum())
            out += [_o(e, "Γκολ ανά ομάδα", m, "O", L, f"{team}: πάνω από {L:g} γκολ", po, "μοντέλο"),
                    _o(e, "Γκολ ανά ομάδα", m, "U", L, f"{team}: κάτω από {L:g} γκολ", 1 - po, "μοντέλο")]
    top = np.argsort(M, axis=None)[::-1][:6]
    for k in top:
        i, j = np.unravel_index(int(k), M.shape)
        out.append(_o(e, "Σωστό σκορ", "CS", f"{i}-{j}", 0, f"Σκορ {i}-{j}", float(M[i, j]), "μοντέλο"))
    i, j = np.unravel_index(int(top[0]), M.shape)
    info["text"].append(f"Πιθανότερο σκορ: **{i}-{j}** ({M[i, j]:.0%})")


def football(conn, e):
    out, info = [], {"text": []}
    eid = e["event_id"]
    ch = bl.choices(e, "1X2")
    ps = {s: bl.leg_prob(conn, _leg(e, "1X2", s))[0] for s in "HDA"}
    if all(v is not None for v in ps.values()):
        for s in "HDA":
            out.append(_o(e, "Τελικό αποτέλεσμα", "1X2", s, 0, ch[s], ps[s], "αγορά", pr._betano(conn, eid, "1X2", s, 0)))
        dch = bl.choices(e, "DC")
        for s, pp in (("1X", ps["H"] + ps["D"]), ("X2", ps["A"] + ps["D"]), ("12", ps["H"] + ps["A"])):
            out.append(_o(e, "Διπλή ευκαιρία", "DC", s, 0, dch[s], pp, "αγορά"))
        b = max(ps, key=ps.get)
        info["text"].append(f"Πιθανότερο αποτέλεσμα: **{ch[b]}** ({ps[b]:.0%})")
    for L in (1.5, 2.5, 3.5):
        po = pr._ou_market(conn, eid, L)
        if po is None:
            continue
        for s, pp in (("O", po), ("U", 1 - po)):
            out.append(_o(e, "Γκολ", "OU", s, L, f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} γκολ", pp, "αγορά",
                          pr._betano(conn, eid, "OU", s, L)))
        if L == 2.5:
            info["text"].append(f"Γκολ: πιθανότερα **{'πάνω' if po >= .5 else 'κάτω'} από 2.5** ({max(po, 1 - po):.0%})")
    try:
        M = _matrix(conn, e)
    except Exception:
        M = None
    if M is not None:
        _mat_markets(e, M, out, info)
    h, a = bl.fd_name(conn, e["code"], e["home"]), bl.fd_name(conn, e["code"], e["away"])
    if h and a:
        for stat, grp, what in (("CORNERS", "Κόρνερ", "κόρνερ"), ("CARDS", "Κάρτες", "κίτρινες κάρτες")):
            try:
                f = cm.fit(conn, e["code"], stat)
                if not f or h not in f["teams"] or a not in f["teams"]:
                    continue
                th, ta = f["teams"][h], f["teams"][a]
                exp = f["mh"] * th["att_h"] * ta["def_a"] + f["ma"] * ta["att_a"] * th["def_h"]
                L0 = float(np.floor(exp) + 0.5)
                for L in (L0 - 1, L0, L0 + 1):
                    if L <= 0:
                        continue
                    po = float(cm.prob(conn, e["code"], stat, h, a, L, "O"))
                    out += [_o(e, grp, stat, "O", L, f"Πάνω από {L:g} {what}", po, "μοντέλο"),
                            _o(e, grp, stat, "U", L, f"Κάτω από {L:g} {what}", 1 - po, "μοντέλο")]
                info["text"].append(f"{grp}: περίπου **{exp:.1f}**")
            except Exception:
                pass
    return out, info


def _el_market(conn, game_id):
    try:
        d = ve._q(conn, "SELECT event_id FROM oa_events WHERE fd_match_id=? LIMIT 1", (str(game_id),))
        if d.empty:
            return None, (None, None)
        oid = d.iloc[0, 0]
        s = ve._q(conn, "SELECT h, a FROM oa_snapshots WHERE event_id=? ORDER BY snapshot_at DESC LIMIT 1", (oid,))
        ph = None
        if not s.empty and pd.notna(s["h"].iloc[0]) and pd.notna(s["a"].iloc[0]):
            q = ve.devig_power([s["h"].iloc[0], s["a"].iloc[0]])
            ph = float(q[0]) if q is not None else None
        b = ve._q(conn, "SELECT h, a FROM oa_book_snapshots WHERE event_id=? AND bookmaker LIKE '%betano%' "
                        "ORDER BY snapshot_at DESC LIMIT 1", (oid,))
        bh = float(b["h"].iloc[0]) if not b.empty and pd.notna(b["h"].iloc[0]) else None
        ba = float(b["a"].iloc[0]) if not b.empty and pd.notna(b["a"].iloc[0]) else None
        return ph, (bh, ba)
    except Exception:
        return None, (None, None)


def basketball(conn, e):
    out, info = [], {"text": []}
    d = bl._bdet(conn, e["event_id"])
    if d is None:
        return out, info
    ch = bl.choices(e, "ML")
    ph, (bh, ba) = _el_market(conn, e["event_id"])
    src = "αγορά"
    if ph is None:
        ph, src, bh, ba = bl.leg_prob(conn, _leg(e, "ML", "H"))[0], "μοντέλο", None, None
    if ph is not None:
        out += [_o(e, "Νικητής", "ML", "H", 0, ch["H"], ph, src, bh), _o(e, "Νικητής", "ML", "A", 0, ch["A"], 1 - ph, src, ba)]
        b = "H" if ph >= .5 else "A"
        info["text"].append(f"Πιθανότερος νικητής: **{ch[b]}** ({max(ph, 1 - ph):.0%})")
    info["text"].append(f"Προβλεπόμενο σκορ: **{d['home_pts']:.0f}-{d['away_pts']:.0f}**")
    L0 = float(np.floor(d["total_mean"]) + 0.5)
    for L in (L0 - 6, L0 - 3, L0, L0 + 3, L0 + 6):
        po = bl.leg_prob(conn, _leg(e, "TOT", "O", L))[0]
        if po is None:
            continue
        out += [_o(e, "Πόντοι", "TOT", "O", L, f"Πάνω από {L:g} πόντους", po, "μοντέλο"),
                _o(e, "Πόντοι", "TOT", "U", L, f"Κάτω από {L:g} πόντους", 1 - po, "μοντέλο")]
    info["text"].append(f"Συνολικοί πόντοι: περίπου **{d['total_mean']:.0f}**")
    return out, info


# ---------------------------------------------------------------- περισσότερα πρωταθλήματα (football-data, δωρεάν)
def _csv(url, path, ttl_h):
    p = pathlib.Path(path)
    if not p.exists() or time.time() - p.stat().st_mtime > ttl_h * 3600:
        r = requests.get(url, headers=UA, timeout=40)
        r.raise_for_status()
        p.write_bytes(r.content)
    try:
        return pd.read_csv(p, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="latin-1")


def _num(r, *cols):
    for c in cols:
        v = r.get(c)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if v == v and v > 1:
            return v
    return None


def _n4(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|afc|sc|ac|as|ss|us|club|cd|ud|rc|sv|vfb|vfl|tsg|fsv|1)\b", " ", s)
    return re.sub(r"[^a-z]", "", s)[:4]


def fd_events(conn, days, covered_codes, covered_pairs):
    try:
        df = _csv("https://www.football-data.co.uk/fixtures.csv", "fd_fixtures.csv", 6)
    except Exception:
        return []
    with conn:
        conn.execute(FD_DDL)
    now = pd.Timestamp.now(tz="UTC")
    end = now + pd.Timedelta(days=days)
    out = []
    for r in df.to_dict("records"):
        div = str(r.get("Div", "")).strip()
        if div not in FD_NAMES or div in covered_codes:
            continue
        tm = str(r.get("Time")) if isinstance(r.get("Time"), str) else "15:00"
        t = None
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
            try:
                t = pd.Timestamp(datetime.strptime(f"{str(r['Date']).strip()} {tm.strip()}", fmt))
                break
            except Exception:
                pass
        if t is None:
            continue
        t = t.tz_localize("Europe/London").tz_convert("UTC")
        if not (now <= t <= end):
            continue
        home, away = str(r["HomeTeam"]).strip(), str(r["AwayTeam"]).strip()
        if (t.date(), _n4(home), _n4(away)) in covered_pairs:
            continue
        eid = f"FD-{div}-{t:%Y%m%d}-{hashlib.md5((home + '|' + away).encode()).hexdigest()[:8]}"
        uk_date = t.tz_convert("Europe/London").strftime("%Y-%m-%d")
        conn.execute("INSERT OR REPLACE INTO fd_events VALUES (?,?,?,?,?,?)",
                     (eid, div, uk_date, home, away, t.strftime("%Y-%m-%dT%H:%M:%SZ")))
        out.append((dict(event_id=eid, sport="football", code=div, home=home, away=away, match=f"{home} - {away}",
                         sort=t.isoformat(), key=f"F|{eid}"), r))
    conn.commit()
    return out


def fd_football(e, r):
    out, info = [], {"text": []}
    H, X, A = _num(r, "AvgH", "B365H", "MaxH"), _num(r, "AvgD", "B365D", "MaxD"), _num(r, "AvgA", "B365A", "MaxA")
    if not (H and X and A):
        return out, info, None
    q = ve.devig_power([H, X, A])
    if q is None:
        return out, info, None
    ps = dict(zip("HDA", map(float, q)))
    ch = {"H": f"Νίκη {e['home']}", "D": "Ισοπαλία", "A": f"Νίκη {e['away']}"}
    for s, price in zip("HDA", (H, X, A)):
        out.append(_o(e, "Τελικό αποτέλεσμα", "1X2", s, 0, ch[s], ps[s], "αγορά", avg=price))
    dch = {"1X": f"{e['home']} ή ισοπαλία", "X2": f"{e['away']} ή ισοπαλία", "12": f"{e['home']} ή {e['away']}"}
    for s, pp in (("1X", ps["H"] + ps["D"]), ("X2", ps["A"] + ps["D"]), ("12", ps["H"] + ps["A"])):
        out.append(_o(e, "Διπλή ευκαιρία", "DC", s, 0, dch[s], pp, "αγορά"))
    b = max(ps, key=ps.get)
    info["text"].append(f"Πιθανότερο αποτέλεσμα: **{ch[b]}** ({ps[b]:.0%})")
    Ov, Un = _num(r, "Avg>2.5", "B365>2.5", "Max>2.5"), _num(r, "Avg<2.5", "B365<2.5", "Max<2.5")
    M = None
    if Ov and Un:
        qo = ve.devig_power([Ov, Un])
        if qo is not None:
            po25 = float(qo[0])
            lam = float(rc.lam_from_main(2.5, po25))
            for L in (1.5, 2.5, 3.5):
                po = po25 if L == 2.5 else float(1 - poisson.cdf(int(math.floor(L)), lam))
                pr_ = {"O": Ov, "U": Un} if L == 2.5 else {}
                for s, pp in (("O", po), ("U", 1 - po)):
                    out.append(_o(e, "Γκολ", "OU", s, L, f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} γκολ", pp,
                                  "αγορά", avg=pr_.get(s)))
            info["text"].append(f"Γκολ: πιθανότερα **{'πάνω' if po25 >= .5 else 'κάτω'} από 2.5** ({max(po25, 1 - po25):.0%})")
            k = np.arange(11)
            best = None
            for sh in np.linspace(0.15, 0.85, 71):
                Mx = np.outer(poisson.pmf(k, lam * sh), poisson.pmf(k, lam * (1 - sh)))
                I, J = np.indices(Mx.shape)
                err = (Mx[I > J].sum() - ps["H"]) ** 2 + (Mx[I < J].sum() - ps["A"]) ** 2
                if best is None or err < best[0]:
                    best = (err, Mx)
            M = best[1] / best[1].sum()
            _mat_markets(e, M, out, info)
    return out, info, M


def fd_score(conn, eid):
    try:
        r = conn.execute("SELECT div, date, home, away FROM fd_events WHERE event_id=?", (eid,)).fetchone()
    except Exception:
        return None
    if not r:
        return None
    div, date, home, away = r
    d = datetime.strptime(date, "%Y-%m-%d")
    y = d.year if d.month >= 7 else d.year - 1
    code = f"{y % 100:02d}{(y + 1) % 100:02d}"
    try:
        df = _csv(f"https://www.football-data.co.uk/mmz4281/{code}/{div}.csv", f"fd_{code}_{div}.csv", 3)
    except Exception:
        return None
    df["_d"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d")
    m = df[(df["HomeTeam"].astype(str).str.strip() == home) & (df["AwayTeam"].astype(str).str.strip() == away) & (df["_d"] == date)]
    if m.empty or pd.isna(m["FTHG"].iloc[0]):
        return None
    return float(m["FTHG"].iloc[0]), float(m["FTAG"].iloc[0])


if not getattr(pr, "_fd_patched", False):
    _orig_score = pr._score

    def _score(conn, sport, eid, _o=_orig_score):
        if str(eid).startswith("FD-"):
            return fd_score(conn, str(eid))
        return _o(conn, sport, eid)

    pr._score = _score
    pr._fd_patched = True


# ---------------------------------------------------------------- όλα μαζί
def build_all(conn, days=3):
    try:
        cm.fit.cache_clear()
    except Exception:
        pass
    MATS.clear()
    ev = bl.events(conn, days)
    events, opts, info = [], {}, {}

    def add(e, o, inf):
        eid = str(e["event_id"])
        events.append(dict(event_id=eid, sport=e["sport"], code=e["code"], comp=comp_name(e["code"]), home=e["home"],
                           away=e["away"], match=e["match"], when=str(e["sort"])))
        opts[eid], info[eid] = o, inf

    for e in (ev.to_dict("records") if not ev.empty else []):
        try:
            o, inf = football(conn, e) if e["sport"] == "football" else basketball(conn, e)
        except Exception as ex:
            o, inf = [], {"text": [], "error": str(ex)}
        if o:
            add(e, o, inf)
    codes = {e["code"] for e in events if e["sport"] == "football"}
    pairs = {(pd.Timestamp(e["when"]).tz_convert("UTC").date() if pd.Timestamp(e["when"]).tzinfo else pd.Timestamp(e["when"]).date(),
              _n4(e["home"]), _n4(e["away"])) for e in events if e["sport"] == "football"}
    import more_leagues as ml
    for e, o, inf, M in ml.extra(conn, days, codes, pairs):
        if M is not None:
            MATS[e["event_id"]] = M
        add(e, o, inf)
    events.sort(key=lambda x: (comp_rank(x["code"]), x["when"]))
    try:
        up = ve._q(conn, "SELECT MAX(snapshot_at) FROM oa_snapshots").iloc[0, 0]
    except Exception:
        up = None
    return dict(events=events, opts=opts, info=info, updated=up)


def flat(data):
    return [o for l in data["opts"].values() for o in l]


def opportunities(data):
    return sorted([o for o in flat(data) if o["kind"] == "go"], key=lambda o: -(o["betano"] * o["p"]))


def near_list(data):
    return sorted([o for o in flat(data) if o["kind"] == "near"], key=lambda o: -(o["betano"] * o["p"]))


def stake(o):
    pc = o["p"] * 0.98
    b = o["betano"] - 1
    f = (b * pc - (1 - pc)) / b / 4
    if f <= 0:
        return 0.0
    return max(round(min(f * BANKROLL, 0.02 * BANKROLL) * 2) / 2, 0.5)


def ready_slips(data, targets=((2.0, "🟢 Ασφαλές"), (5.0, "🟡 Μεσαίο"), (40.0, "🔴 Μεγάλο"))):
    cand = [o for o in flat(data) if o["src"] == "αγορά" and o["betano"] and 1.15 <= o["betano"] <= MAX_ODDS
            and o["market"] in ("1X2", "OU", "ML")]
    by = {}
    for o in sorted(cand, key=lambda o: -(o["betano"] * o["p"])):
        by.setdefault(o["event_id"], []).append(o)
    cand = sorted([o for l in by.values() for o in l[:2]], key=lambda o: -(o["betano"] * o["p"]))[:28]
    out = []
    for target, name in targets:
        best = None
        for k in (1, 2, 3, 4):
            for c in itertools.combinations(cand, k):
                if len({o["event_id"] for o in c}) < k:
                    continue
                od = math.prod(o["betano"] for o in c)
                if not (target <= od <= target * 1.25):
                    continue
                p = math.prod(o["p"] for o in c)
                if best is None or p > best[1]:
                    best = (c, p, od)
        if best:
            out.append(dict(name=name, target=target, legs=[dict(o) for o in best[0]], p=best[1], odds=best[2],
                            ev=best[2] * best[1] - 1))
    return out


# ---------------------------------------------------------------- «φτιάξε μου παρολί»
def _dp(groups, target, K, step=0.01, slack=1.3):
    lo = int(math.ceil(math.log(target) / step))
    hi = int(math.ceil(math.log(target * slack) / step))
    W = hi + 1
    NEG = -1e18
    dp = np.full((K + 1, W), NEG)
    dp[0, 0] = 0.0
    back = []
    for items in groups:
        new = dp.copy()
        ch = np.full((K + 1, W), -1, dtype=np.int32)
        for idx, x in enumerate(items):
            w = int(round(math.log(x["used_price"]) / step))
            if w <= 0 or w >= W:
                continue
            cand = dp[:-1, :W - w] + math.log(x["p"])
            sub = new[1:, w:]
            better = cand > sub
            sub[better] = cand[better]
            ch[1:, w:][better] = idx
        back.append(ch)
        dp = new
    region = dp[1:, lo:hi + 1]
    if region.size == 0 or region.max() < NEG / 2:
        return None
    k, w = np.unravel_index(int(np.argmax(region)), region.shape)
    k, w = int(k) + 1, int(w) + lo
    legs = []
    for g in range(len(groups) - 1, -1, -1):
        if k == 0:
            break
        c = back[g][k, w]
        if c >= 0:
            x = groups[g][c]
            legs.append(x)
            k -= 1
            w -= int(round(math.log(x["used_price"]) / step))
    return legs[::-1] if k == 0 and w == 0 else None


def build_parlay(data, target, max_legs=4, when="Όλες", groups=None, est=False, n_alt=3, min_p=0.12):
    now = pd.Timestamp.now(tz="UTC")
    today = pd.Timestamp.now(tz="Europe/Athens").date()
    want = {"Σήμερα": today, "Αύριο": today + timedelta(days=1)}.get(when)
    by_ev = {}
    for eid, os_ in data["opts"].items():
        for o in os_:
            t = pd.Timestamp(o["when"])
            t = t.tz_localize("UTC") if t.tzinfo is None else t
            if t <= now or (want and t.tz_convert("Europe/Athens").date() != want):
                continue
            if (groups and o["group"] not in groups) or o["p"] < min_p:
                continue
            price, is_est = o.get("price"), False
            if not price:
                if not est:
                    continue
                price, is_est = round(1 / (o["p"] * EST_MARGIN), 2), True
            if price < 1.15:
                continue
            by_ev.setdefault(eid, []).append(dict(o, used_price=float(price), est=is_est))
    res, excluded = [], set()
    for _ in range(n_alt + 2):
        if len(res) >= n_alt:
            break
        gl = [[x for x in l if x["key"] not in excluded] for l in by_ev.values()]
        gl = [g for g in gl if g]
        sol = _dp(gl, target, max_legs) if gl else None
        if not sol:
            break
        if math.prod(x["used_price"] for x in sol) < target * 0.999:
            excluded |= {sol[0]["key"]}
            continue
        P = math.prod(x["p"] for x in sol)
        od = math.prod(x["used_price"] for x in sol)
        res.append(dict(legs=sol, p=P, odds=od, ev=od * P - 1, est=any(x["est"] for x in sol)))
        excluded |= {x["key"] for x in sol}
    return res


def slip_prob(conn, legs):
    groups = {}
    for l in legs:
        groups.setdefault(l["event_id"], []).append(l)
    P, approx = 1.0, False
    for eid, ls in groups.items():
        pp = math.prod(l["p"] for l in ls)
        if len(ls) > 1:
            if ls[0]["sport"] == "football" and all(l["market"] in GOAL for l in ls):
                try:
                    e = dict(ls[0], sort=ls[0]["when"], event_id=eid, key=f"F|{eid}")
                    M = _matrix(conn, e)
                    I, J = np.indices(M.shape)
                    masks = [_ind(l, I, J) for l in ls]
                    joint = float(M[np.logical_and.reduce(masks)].sum())
                    if joint <= 1e-12:
                        return 0.0, False
                    marg = math.prod(float(M[m].sum()) for m in masks)
                    pp = min(pp * joint / marg, min(l["p"] for l in ls))
                except Exception:
                    approx = True
            else:
                approx = True
        P *= pp
    return P, approx


def log_predictions(conn, data):
    with conn:
        conn.execute(pr.DDL)
    now = storage.utcnow()
    for eid, os_ in data["opts"].items():
        tot = sorted({o["line"] for o in os_ if o["market"] == "TOT"})
        mid = tot[len(tot) // 2] if tot else None
        best = {}
        for o in os_:
            m = o["market"]
            if m in ("1X2", "ML", "BTTS") or (m == "OU" and o["line"] == 2.5) or (m == "TOT" and o["line"] == mid):
                k = (m, o["line"])
                if k not in best or o["p"] > best[k]["p"]:
                    best[k] = o
        for o in best.values():
            conn.execute(
                "INSERT OR IGNORE INTO pred_log (pred_key, made_at, event_id, sport, league, match, commence_time, market, "
                "sel, line, label, p, odds, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'open')",
                (f"{o['event_id']}|{o['market']}|{o['line']:g}", now, o["event_id"], o["sport"], o["code"], o["match"],
                 o["when"], o["market"], o["sel"], o["line"], o["label"], o["p"], o["betano"]))
    conn.commit()
