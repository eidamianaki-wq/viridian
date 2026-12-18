"""BETIQ — EuroLeague/EuroCup: φόρμα, ρεκόρ, μεταξύ τους, κορυφαίοι παίκτες, πιθανές απουσίες,
handicap πόντων και στατιστικά παικτών (αρνητική διωνυμική με όλα τα λεπτά, όπως στο στάδιο 2Β)."""
import math, re
import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm

import builder as bl
import ui_data as ud

DIAG = {}
_C = {}
SD_MARGIN = 12.5
STATS = [("PTS", "πόντους"), ("TPM", "τρίποντα"), ("REB", "ριμπάουντ"), ("AST", "ασίστ"),
         ("PRA", "πόντους+ριμπάουντ+ασίστ")]


KEEP_UP = {"II", "III", "IV", "JR", "JR.", "SR", "SR."}


def _nice(n):
    n = str(n).strip()
    if "," in n:
        last, first = n.split(",", 1)
        n = f"{first.strip()} {last.strip()}"
    out = []
    for w in n.split():
        if w.upper() in KEEP_UP:
            out.append(w.upper() if "." not in w else w.capitalize())
        else:
            out.append("-".join(p.capitalize() for p in w.split("-")))
    return " ".join(out)


def reset():
    _C.clear()
    DIAG.clear()


def _games(conn):
    if "g" not in _C:
        _C["g"] = pd.read_sql("SELECT * FROM basket_games", conn)
    return _C["g"]


def _find(lc, pats):
    for p in pats:
        for k, v in lc.items():
            if re.fullmatch(p, k):
                return v
    return None


def _schema(conn, e):
    g = _games(conn)
    row = g[g["game_id"].astype(str) == str(e["event_id"])]
    if row.empty:
        return None
    r = row.iloc[0]
    hc = next((c for c in g.columns if str(r[c]).strip() == str(e["home"]).strip()), None)
    ac = next((c for c in g.columns if str(r[c]).strip() == str(e["away"]).strip()), None)
    dc = None
    for c in g.columns:
        if any(k in c.lower() for k in ("date", "time", "start")):
            if pd.to_datetime(g[c], utc=True, errors="coerce").notna().mean() > 0.8:
                dc = c
                break
    sc = next((c for c in g.columns if c.lower() in ("season", "season_code", "seasoncode", "season_id")), None)
    cc = next((c for c in g.columns if "comp" in c.lower()), None)
    DIAG["games_cols"] = dict(home=hc, away=ac, date=dc, season=sc, comp=cc)
    return dict(h=hc, a=ac, d=dc, s=sc, c=cc, row=r)


def _hist(conn, sch, team):
    g = _games(conn)
    m = g[((g[sch["h"]] == team) | (g[sch["a"]] == team)) & (g["played"] == 1)].copy()
    if sch["c"]:
        m = m[m[sch["c"]] == sch["row"][sch["c"]]]
    if sch["d"]:
        m["_t"] = pd.to_datetime(m[sch["d"]], utc=True, errors="coerce")
        m = m.sort_values("_t", ascending=False)
    else:
        m = m.iloc[::-1]
    return m


def team_block(conn, sch, team):
    m = _hist(conn, sch, team)
    if sch["s"]:
        ms = m[m[sch["s"]] == sch["row"][sch["s"]]]
    elif sch["d"]:
        ms = m[m["_t"] > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=150)]
    else:
        ms = m.head(34)
    rows = []
    for _, r in ms.iterrows():
        home = r[sch["h"]] == team
        pf, pa = (r["home_score"], r["away_score"]) if home else (r["away_score"], r["home_score"])
        rows.append((bool(home), float(pf), float(pa), str(r[sch["a"]] if home else r[sch["h"]])))
    w = sum(pf > pa for _, pf, pa, _ in rows)
    hw = sum(pf > pa for h, pf, pa, _ in rows if h)
    hn = sum(1 for h, *_ in rows if h)
    aw = sum(pf > pa for h, pf, pa, _ in rows if not h)
    an = len(rows) - hn
    return dict(name=team, rec=f"{w}-{len(rows) - w}", home=f"{hw}-{hn - hw}", away=f"{aw}-{an - aw}",
                ppg=float(np.mean([x[1] for x in rows])) if rows else None,
                oppg=float(np.mean([x[2] for x in rows])) if rows else None,
                form=[dict(o=o, h=h, s=f"{pf:.0f}-{pa:.0f}", w=bool(pf > pa)) for h, pf, pa, o in rows[:5]],
                players=[], absent=[])


def h2h(conn, sch, home, away):
    g = _games(conn)
    m = g[(((g[sch["h"]] == home) & (g[sch["a"]] == away)) | ((g[sch["h"]] == away) & (g[sch["a"]] == home)))
          & (g["played"] == 1)].copy()
    if sch["d"]:
        m["_t"] = pd.to_datetime(m[sch["d"]], utc=True, errors="coerce")
        m = m.sort_values("_t", ascending=False)
    out = []
    for _, r in m.head(4).iterrows():
        d = r["_t"].tz_convert("Europe/Athens").strftime("%d/%m/%Y") if sch["d"] and pd.notna(r["_t"]) else ""
        out.append(dict(d=d, m=f"{r[sch['h']]} - {r[sch['a']]}", s=f"{r['home_score']:.0f}-{r['away_score']:.0f}"))
    return out


def _ptable(conn):
    if "pt" in _C:
        return _C["pt"]
    res = None
    gids = set(_games(conn)["game_id"].astype(str))
    for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        if t == "basket_games":
            continue
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')]
        lc = {c.lower(): c for c in cols}
        if not any("player" in c for c in lc):
            continue
        pts = _find(lc, [r"points", r"pts", r"player_?points"])
        gc = [lc[c] for c in lc if "game" in c]
        if not pts or not gc:
            continue
        df = pd.read_sql(f'SELECT * FROM "{t}"', conn)
        best = max(gc, key=lambda c: df[c].astype(str).isin(gids).mean())
        if df[best].astype(str).isin(gids).mean() < 0.5:
            continue
        res = dict(t=t, df=df, gid=best, pts=pts,
                   name=_find(lc, [r"player(_?name)?", r"name", r"player.*name.*"]),
                   pid=_find(lc, [r"player_?id", r"playerid", r"player_?code", r"id_?player"]),
                   team=_find(lc, [r"team", r"team_?code", r"team_?name", r"club", r"club_?code", r"team.*"]),
                   min=_find(lc, [r"min", r"mins", r"minutes", r"minutes_?played", r".*minutes.*"]),
                   tpm=_find(lc, [r"fg3m", r"fieldgoalsmade3", r"three_?pointers?_?made", r"3pm", r"fg3_?made", r"threes",
                                  r"three_?made", r"tpm", r".*made_?3.*", r".*3.*made.*"]),
                   reb=_find(lc, [r"totalrebounds", r"total_?rebounds", r"rebounds", r"reb", r"trb", r"tot_?reb"]),
                   ast=_find(lc, [r"assistances", r"assists", r"ast", r"assist"]))
        res["pid"] = res["pid"] or res["name"]
        if res["pid"] and res["team"]:
            break
        res = None
    _C["pt"] = res
    DIAG["players"] = ({k: v for k, v in res.items() if k != "df"} if res else "δεν βρέθηκε πίνακας παικτών")
    return res


def _minutes(s):
    def f(x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return np.nan
        if isinstance(x, str):
            x = x.strip()
            if x.upper() in ("DNP", "", "NONE"):
                return 0.0
            if ":" in x:
                try:
                    mm, ss = x.split(":")[:2]
                    return int(mm) + int(ss) / 60
                except ValueError:
                    return np.nan
            try:
                return float(x)
            except ValueError:
                return np.nan
        return float(x)
    v = s.map(f).astype(float)
    return v / 60 if v.max(skipna=True) > 100 else v


def _vals(gp, pt, st):
    if st == "PRA":
        return sum(pd.to_numeric(gp[pt[c]], errors="coerce").fillna(0) for c in ("pts", "reb", "ast"))
    return pd.to_numeric(gp[pt[{"PTS": "pts", "TPM": "tpm", "REB": "reb", "AST": "ast"}[st]]], errors="coerce").fillna(0)


def _kdisp(pt, st):
    key = "k_" + st
    if key in _C:
        return _C[key]
    df = pt["df"]
    if pt["min"]:
        df = df[_minutes(df[pt["min"]]).fillna(1) > 0]
    v = _vals(df, pt, st)
    g = pd.DataFrame({"pid": df[pt["pid"]].values, "v": v.values}).groupby("pid")["v"].agg(["mean", "var", "count"])
    g = g[g["count"] >= 8]
    den = float((g["var"] - g["mean"]).clip(lower=0).sum())
    k = float(np.clip((g["mean"] ** 2).sum() / den, 1, 300)) if den > 0 else 300.0
    _C[key] = k
    return k


def _team_val(conn, pt, sch, team):
    g = _games(conn)
    gids = set(g[((g[sch["h"]] == team) | (g[sch["a"]] == team)) & (g["played"] == 1)]["game_id"].astype(str))
    sub = pt["df"][pt["df"][pt["gid"]].astype(str).isin(gids)]
    if sub.empty:
        return None
    return sub.groupby(pt["team"])[pt["gid"]].nunique().idxmax()


def _players(conn, pt, sch, team, last, e2):
    tv = _team_val(conn, pt, sch, team)
    if tv is None or not last:
        return [], [], []
    df = pt["df"]
    d = df[(df[pt["team"]].astype(str) == str(tv)) & (df[pt["gid"]].astype(str).isin(last))].copy()
    if pt["name"]:
        d = d[~d[pt["name"]].astype(str).str.strip().str.lower().isin(["team", "total", "totals"])]
    d["_g"] = d[pt["gid"]].astype(str)
    d["_ord"] = d["_g"].map({g: i for i, g in enumerate(last)})
    d["_min"] = _minutes(d[pt["min"]]) if pt["min"] else np.nan
    played = d[d["_min"].fillna(1) > 0]
    disp, absent, cand = [], [], []
    for pid, gp in played.groupby(pt["pid"]):
        gp = gp.sort_values("_ord")
        name = _nice(gp[pt["name"]].iloc[0]) if pt["name"] else str(pid)
        apps = set(gp["_g"])
        if len(apps) >= 5 and not (apps & set(last[:2])) and len(last) >= 3:
            absent.append(name)
            continue
        t5 = gp.head(5)
        row = dict(n=name, min=float(t5["_min"].mean()) if pt["min"] else None)
        for st, key in (("PTS", "pts"), ("TPM", "tpm"), ("REB", "reb"), ("AST", "ast")):
            row[key] = float(_vals(t5, pt, st).mean()) if pt[key] else 0.0
        disp.append(row)
        if len(apps) >= 3 and (apps & set(last[:3])) and (row["min"] is None or row["min"] >= 15):
            cand.append((row["min"] if row["min"] is not None else row["pts"], pid, name, gp))
    disp.sort(key=lambda r: -(r["min"] if r["min"] is not None else r["pts"]))
    props = []
    for _, pid, name, gp in sorted(cand, key=lambda x: -x[0])[:5]:
        mk_id = re.sub(r"[^A-Za-z0-9]", "", str(pid))[:24] or str(abs(hash(name)) % 10 ** 8)
        for st, word in STATS:
            if (st == "PRA" and not (pt["pts"] and pt["reb"] and pt["ast"])) or (st != "PRA" and not pt[{"PTS": "pts", "TPM": "tpm", "REB": "reb", "AST": "ast"}[st]]):
                continue
            v = _vals(gp, pt, st).values[:10]
            w = 0.85 ** np.arange(len(v))
            m = float((v * w).sum() / w.sum())
            if m < (0.6 if st == "TPM" else 1.5):
                continue
            k = _kdisp(pt, st)
            L = math.floor(m) + 0.5
            po = float(1 - nbinom.cdf(math.floor(L), k, k / (k + m)))
            mk = f"P_{st}_{mk_id}"
            props += [ud._o(e2, "Παίκτες", mk, "O", L, f"{name}: πάνω από {L:g} {word}", po, "μοντέλο"),
                      ud._o(e2, "Παίκτες", mk, "U", L, f"{name}: κάτω από {L:g} {word}", 1 - po, "μοντέλο")]
    return disp[:6], absent, props


def _bdet(conn, eid):
    for x in (eid, int(eid) if str(eid).isdigit() else None):
        if x is None:
            continue
        try:
            d = bl._bdet(conn, x)
            if d is not None:
                return d
        except Exception:
            pass
    return None


def build(conn, e):
    sch = _schema(conn, e)
    if not sch or not sch["h"] or not sch["a"]:
        DIAG.setdefault("skip", []).append(e["match"])
        return [], None
    e2 = dict(e, sort=e["when"])
    xi = dict(home=team_block(conn, sch, e["home"]), away=team_block(conn, sch, e["away"]), h2h=h2h(conn, sch, e["home"], e["away"]))
    opts = []
    d = _bdet(conn, e["event_id"])
    if d is not None:
        mu = float(d["home_pts"] - d["away_pts"])
        h0 = -(math.floor(mu) + 0.5)
        for h in (h0 - 3, h0, h0 + 3):
            ph = float(1 - norm.cdf(-h, loc=mu, scale=SD_MARGIN))
            opts += [ud._o(e2, "Handicap", "HCP", "H", h, f"{e['home']} {h:+g}", ph, "μοντέλο"),
                     ud._o(e2, "Handicap", "HCP", "A", h, f"{e['away']} {-h:+g}", 1 - ph, "μοντέλο")]
    pt = _ptable(conn)
    if pt:
        for side, team in (("home", e["home"]), ("away", e["away"])):
            last = [str(x) for x in _hist(conn, sch, team)["game_id"].head(10)]
            disp, absent, props = _players(conn, pt, sch, team, last, e2)
            xi[side]["players"], xi[side]["absent"] = disp, absent
            opts += props
    return opts, xi
