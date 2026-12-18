"""BETIQ — περισσότερα πρωταθλήματα, δωρεάν.
Α. football-data fixtures (μέσος όρος αποδόσεων εταιρειών), όταν έχει αγώνες για τις επόμενες μέρες.
Β. Αλλιώς: πρόγραμμα από The Odds API (/events — δεν χρεώνει credits· αν δει χρέωση, σταματά για πάντα)
   + δικό μας μοντέλο Poisson από τα αποτελέσματα των 3 τελευταίων σεζόν (football-data)."""
import difflib, hashlib, json, os, pathlib, re, time, unicodedata
import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson

import ui_data as ud

KEYS = {"soccer_efl_champ": "E1", "soccer_netherlands_eredivisie": "N1", "soccer_portugal_primeira_liga": "P1",
        "soccer_turkey_super_league": "T1", "soccer_belgium_first_div": "B1", "soccer_spl": "SC0",
        "soccer_germany_bundesliga2": "D2", "soccer_italy_serie_b": "I2", "soccer_spain_segunda_division": "SP2",
        "soccer_france_ligue_two": "F2", "soccer_england_league1": "E2", "soccer_england_league2": "E3",
        "soccer_france_ligue_one": "F1"}
ALIAS = {"QPR": "Queens Park Rangers", "West Brom": "West Bromwich Albion", "Sheffield Weds": "Sheffield Wednesday",
         "Nott'm Forest": "Nottingham Forest", "Man United": "Manchester United", "Man City": "Manchester City",
         "Wolves": "Wolverhampton Wanderers", "Bristol Rvs": "Bristol Rovers", "MK Dons": "Milton Keynes Dons",
         "Peterboro": "Peterborough United", "AFC Wimbledon": "Wimbledon", "Sp Lisbon": "Sporting Lisbon",
         "Sp Braga": "Braga", "For Sittard": "Fortuna Sittard", "Nijmegen": "NEC Nijmegen", "Oxford": "Oxford United",
         "Cambridge": "Cambridge United", "Paris SG": "Paris Saint Germain", "St Etienne": "Saint Etienne",
         "Inverness C": "Inverness Caledonian Thistle", "Dundee United": "Dundee United", "Ath Bilbao": "Athletic Bilbao",
         "Sociedad B": "Real Sociedad B", "Sp Gijon": "Sporting Gijon", "Gil Vicente": "Gil Vicente",
         "Club Brugge": "Club Brugge", "St Truiden": "Sint Truiden", "Waregem": "Zulte Waregem", "Guimaraes": "Vitoria SC"}
STOP = {"fc", "afc", "cf", "sc", "ac", "as", "cd", "ud", "sd", "rc", "sv", "vfl", "vfb", "fsv", "tsg", "club", "de",
        "calcio", "fk", "sk", "bk", "if", "kv", "krc", "rsc", "1", "the", "and"}
FLAG = pathlib.Path("oa_events_costs.flag")
DIAG = {}
_MODELS = {}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", s).split() if w not in STOP)


def _match(name, fd_names):
    cands = {_norm(ALIAS.get(x, x)): x for x in fd_names}
    n = _norm(name)
    if n in cands:
        return cands[n]
    for k, v in cands.items():
        if k and n and (k in n or n in k):
            return v
    m = difflib.get_close_matches(n, list(cands), 1, 0.6)
    return cands[m[0]] if m else None


def _oa_events(key):
    p = pathlib.Path(f"oa_events_{key}.json")
    if p.exists() and time.time() - p.stat().st_mtime < 3 * 3600:
        return json.loads(p.read_text())
    k = os.environ.get("ODDS_API_KEY")
    if not k or FLAG.exists():
        return []
    try:
        r = requests.get(f"https://api.the-odds-api.com/v4/sports/{key}/events",
                         params={"apiKey": k, "dateFormat": "iso"}, timeout=20)
    except Exception as ex:
        DIAG.setdefault("errors", []).append(f"{key}: {ex}")
        return []
    cost = r.headers.get("x-requests-last")
    DIAG.setdefault("calls", []).append((key, r.status_code, cost, r.headers.get("x-requests-remaining")))
    if cost not in (None, "0"):
        FLAG.write_text(f"{key} cost {cost}")
        DIAG["stopped"] = f"Το /events χρέωσε {cost} credits — σταμάτησε για πάντα."
    if r.status_code != 200:
        return []
    js = r.json()
    p.write_text(json.dumps(js))
    return js


def _hist(div):
    now = pd.Timestamp.now()
    start = now.year if now.month >= 7 else now.year - 1
    frames = []
    for s in (start - 2, start - 1, start):
        code = f"{s % 100:02d}{(s + 1) % 100:02d}"
        try:
            frames.append(ud._csv(f"https://www.football-data.co.uk/mmz4281/{code}/{div}.csv", f"fd_{code}_{div}.csv",
                                  3 if s == start else 24 * 30))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else None


def _fit(df, half_life=180.0):
    df = df.dropna(subset=["FTHG", "FTAG", "HomeTeam", "AwayTeam"]).copy()
    df["d"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["d"])
    teams = sorted(set(df["HomeTeam"].astype(str).str.strip()) | set(df["AwayTeam"].astype(str).str.strip()))
    ix = {t: i for i, t in enumerate(teams)}
    h = df["HomeTeam"].astype(str).str.strip().map(ix).values
    a = df["AwayTeam"].astype(str).str.strip().map(ix).values
    gh, ga = df["FTHG"].astype(float).values, df["FTAG"].astype(float).values
    w = 0.5 ** ((pd.Timestamp.now() - df["d"]).dt.days.values / half_life)
    n = len(teams)
    att, de, g, base = np.ones(n), np.ones(n), 1.25, max(float(np.average((gh + ga) / 2, weights=w)), 0.5)
    bc = lambda idx, v: np.bincount(idx, weights=v, minlength=n)
    for _ in range(80):
        att = (bc(h, w * gh) + bc(a, w * ga)) / np.maximum(bc(h, w * base * g * de[a]) + bc(a, w * base * de[h]), 1e-9)
        att = np.clip(att, 0.05, 20)
        att /= np.exp(np.mean(np.log(att)))
        de = (bc(a, w * gh) + bc(h, w * ga)) / np.maximum(bc(a, w * base * g * att[h]) + bc(h, w * base * att[a]), 1e-9)
        de = np.clip(de, 0.05, 20)
        de /= np.exp(np.mean(np.log(de)))
        g = float(np.sum(w * gh) / np.sum(w * base * att[h] * de[a]))
        base = float(np.sum(w * (gh + ga)) / np.sum(w * (g * att[h] * de[a] + att[a] * de[h])))
    ws = bc(h, w) + bc(a, w)
    k = ws / (ws + 3.0)
    att, de = np.exp(np.log(att) * k), np.exp(np.log(de) * k)
    return dict(teams=teams, ix=ix, att=att, de=de, g=g, base=base)


def _model(div):
    m = _MODELS.get(div)
    if m and time.time() - m["t"] < 6 * 3600:
        return m["m"]
    df = _hist(div)
    mod = _fit(df) if df is not None and len(df) > 50 else None
    _MODELS[div] = dict(t=time.time(), m=mod)
    return mod


def model_opts(e, M):
    out, info = [], {"text": []}
    I, J = np.indices(M.shape)
    ps = {"H": float(M[I > J].sum()), "D": float(M[I == J].sum()), "A": float(M[I < J].sum())}
    ch = {"H": f"Νίκη {e['home']}", "D": "Ισοπαλία", "A": f"Νίκη {e['away']}"}
    for s in "HDA":
        out.append(ud._o(e, "Τελικό αποτέλεσμα", "1X2", s, 0, ch[s], ps[s], "μοντέλο"))
    dch = {"1X": f"{e['home']} ή ισοπαλία", "X2": f"{e['away']} ή ισοπαλία", "12": f"{e['home']} ή {e['away']}"}
    for s, pp in (("1X", ps["H"] + ps["D"]), ("X2", ps["A"] + ps["D"]), ("12", ps["H"] + ps["A"])):
        out.append(ud._o(e, "Διπλή ευκαιρία", "DC", s, 0, dch[s], pp, "μοντέλο"))
    b = max(ps, key=ps.get)
    info["text"].append(f"Πιθανότερο αποτέλεσμα: **{ch[b]}** ({ps[b]:.0%})")
    for L in (1.5, 2.5, 3.5):
        po = float(M[I + J > L].sum())
        for s, pp in (("O", po), ("U", 1 - po)):
            out.append(ud._o(e, "Γκολ", "OU", s, L, f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} γκολ", pp, "μοντέλο"))
        if L == 2.5:
            info["text"].append(f"Γκολ: πιθανότερα **{'πάνω' if po >= .5 else 'κάτω'} από 2.5** ({max(po, 1 - po):.0%})")
    ud._mat_markets(e, M, out, info)
    info["text"].append("🔸 Εδώ δεν υπάρχουν αποδόσεις εταιρειών — όλα βγαίνουν από δικό μας μοντέλο.")
    return out, info


def extra(conn, days, codes, pairs):
    DIAG.clear()
    out, got = [], set()
    try:
        fx = ud.fd_events(conn, days, codes, pairs)
    except Exception as ex:
        fx = []
        DIAG["fixtures_error"] = str(ex)
    for e, r in fx:
        try:
            o, inf, M = ud.fd_football(e, r)
        except Exception as ex:
            DIAG.setdefault("errors", []).append(f"fixtures {e['match']}: {ex}")
            continue
        if o:
            out.append((e, o, inf, M))
            got.add(e["code"])
    DIAG["from_fixtures"] = len(out)
    now = pd.Timestamp.now(tz="UTC")
    end = now + pd.Timedelta(days=days)
    with conn:
        conn.execute(ud.FD_DDL)
    n_model, unmatched = 0, []
    for key, div in KEYS.items():
        if div in codes or div in got:
            continue
        evs = [x for x in _oa_events(key) if now <= pd.Timestamp(x["commence_time"]) <= end]
        if not evs:
            continue
        mod = _model(div)
        if mod is None:
            DIAG.setdefault("errors", []).append(f"{div}: δεν βρέθηκε ιστορικό αποτελεσμάτων")
            continue
        for x in evs:
            t = pd.Timestamp(x["commence_time"]).tz_convert("UTC")
            fh, fa = _match(x["home_team"], mod["teams"]), _match(x["away_team"], mod["teams"])
            if not fh or not fa or fh == fa:
                unmatched.append(f"{x['home_team']} - {x['away_team']}")
                continue
            if (t.date(), ud._n4(x["home_team"]), ud._n4(x["away_team"])) in pairs:
                continue
            i, j = mod["ix"][fh], mod["ix"][fa]
            lh = mod["base"] * mod["g"] * mod["att"][i] * mod["de"][j]
            la = mod["base"] * mod["att"][j] * mod["de"][i]
            k = np.arange(11)
            M = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
            M /= M.sum()
            eid = f"FD-{div}-{t:%Y%m%d}-{hashlib.md5((fh + '|' + fa).encode()).hexdigest()[:8]}"
            conn.execute("INSERT OR REPLACE INTO fd_events VALUES (?,?,?,?,?,?)",
                         (eid, div, t.tz_convert("Europe/London").strftime("%Y-%m-%d"), fh, fa,
                          t.strftime("%Y-%m-%dT%H:%M:%SZ")))
            e = dict(event_id=eid, sport="football", code=div, home=x["home_team"], away=x["away_team"],
                     match=f"{x['home_team']} - {x['away_team']}", sort=t.isoformat(), key=f"F|{eid}")
            o, inf = model_opts(e, M)
            out.append((e, o, inf, M))
            n_model += 1
    conn.commit()
    DIAG["from_model"] = n_model
    DIAG["unmatched"] = unmatched
    return out


def fixtures_report():
    try:
        df = ud._csv("https://www.football-data.co.uk/fixtures.csv", "fd_fixtures.csv", 6)
    except Exception as ex:
        return f"δεν κατέβηκε: {ex}"
    d = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return (f"{len(df)} αγώνες, ημερομηνίες {d.min():%d/%m}–{d.max():%d/%m}, "
            f"πρωταθλήματα: {', '.join(sorted(df['Div'].astype(str).unique()))}")
