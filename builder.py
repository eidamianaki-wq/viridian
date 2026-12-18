"""BETIQ — «Φτιάξε το δικό σου παρολί»: οποιαδήποτε επιλογή ποδοσφαίρου/μπάσκετ, πιθανότητα και δυσκολία.
Γκολ στον ίδιο αγώνα: ακριβής κοινή πιθανότητα από τον πίνακα σκορ Dixon-Coles.
Άλλοι συνδυασμοί στον ίδιο αγώνα: γινόμενο με ρητή επισήμανση «κατά προσέγγιση».
"""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config
import count_models as cm
import football_models as fm
import odds_api as oa
import player_props as pp
import recommend as rc
import value_engine as ve

GR_DAYS = ["Δευ", "Τρι", "Τετ", "Πεμ", "Παρ", "Σαβ", "Κυρ"]
FOOT = {"1X2": "Αποτέλεσμα (νίκη / ισοπαλία)", "DC": "Διπλή ευκαιρία", "OU": "Γκολ — Πάνω/Κάτω",
        "BTTS": "Σκοράρουν και οι δύο ομάδες", "TEAM_H": "Γκολ γηπεδούχου — Πάνω/Κάτω",
        "TEAM_A": "Γκολ φιλοξενούμενου — Πάνω/Κάτω", "CS": "Ακριβές σκορ", "CORNERS": "Κόρνερ (σύνολο) — Πάνω/Κάτω",
        "CARDS": "Κίτρινες κάρτες (σύνολο) — Πάνω/Κάτω", "SOT": "Σουτ στην εστία (σύνολο) — Πάνω/Κάτω",
        "SHOTS": "Σουτ (σύνολο) — Πάνω/Κάτω"}
BASK = {"ML": "Νικητής (μετράει και η παράταση)", "HCP": "Handicap πόντων", "TOT": "Σύνολο πόντων — Πάνω/Κάτω",
        "TT_H": "Πόντοι γηπεδούχου — Πάνω/Κάτω", "TT_A": "Πόντοι φιλοξενούμενου — Πάνω/Κάτω",
        "PROP": "Παίκτης (πόντοι, ριμπάουντ, ασίστ, τρίποντα…)"}
KIND = {"1X2": "sel", "DC": "sel", "BTTS": "sel", "ML": "sel", "CS": "cs", "HCP": "hcp", "PROP": "prop"}
FIXED_LINES = {"OU": [0.5, 1.5, 2.5, 3.5, 4.5], "TEAM_H": [0.5, 1.5, 2.5], "TEAM_A": [0.5, 1.5, 2.5],
               "CORNERS": [6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5], "CARDS": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
               "SOT": [4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5], "SHOTS": [17.5, 19.5, 21.5, 23.5, 25.5, 27.5]}
PROP_STATS = {"PTS": "Πόντοι", "REB": "Ριμπάουντ", "AST": "Ασίστ", "3PM": "Τρίποντα", "PRA": "Πόντοι+Ριμπάουντ+Ασίστ",
              "PR": "Πόντοι+Ριμπάουντ", "PA": "Πόντοι+Ασίστ", "RA": "Ριμπάουντ+Ασίστ", "STL": "Κλεψίματα", "BLK": "Κοψίματα"}
GOAL = {"1X2", "DC", "OU", "BTTS", "TEAM_H", "TEAM_A", "CS"}
_DC = {}


def kind(m):
    return KIND.get(m, "ou")


def _when(ts):
    x = pd.Timestamp(ts).tz_convert("Europe/Athens")
    return f"{GR_DAYS[x.weekday()]} {x.strftime('%d/%m %H:%M')}"


def events(conn, days=4):
    now = pd.Timestamp.now(tz="UTC")
    f = ve._q(conn, "SELECT event_id, fd_code, commence_time, home_team, away_team FROM oa_events "
                    "WHERE commence_time > ? AND commence_time <= ? AND fd_code != 'EL'",
              (rc.iso(now), rc.iso(now + pd.Timedelta(days=days))))
    rows = [dict(key=f"F|{r.event_id}", sport="football", event_id=r.event_id, code=r.fd_code, home=r.home_team,
                 away=r.away_team, match=f"{r.home_team} - {r.away_team}", sort=r.commence_time,
                 pop=rc.POP.get(r.fd_code, 99),
                 title=f"⚽ {_when(r.commence_time)} · {rc.NAMES.get(r.fd_code, r.fd_code)} · {r.home_team} - {r.away_team}")
            for r in f.itertuples()]
    g = ve._q(conn, "SELECT game_id, competition, game_date, home_team, away_team FROM basket_games "
                    "WHERE played=0 AND game_date BETWEEN ? AND ?",
              (date.today().isoformat(), (date.today() + timedelta(days=days)).isoformat()))
    rows += [dict(key=f"B|{r.game_id}", sport="basketball", event_id=r.game_id, code=r.competition, home=r.home_team,
                  away=r.away_team, match=f"{r.home_team} - {r.away_team}", sort=f"{r.game_date}T00:00:00Z",
                  pop=0 if r.competition == "E" else 50,
                  title=f"🏀 {r.game_date} · {config.EL_COMPETITIONS.get(r.competition, r.competition)} · {r.home_team} - {r.away_team}")
             for r in g.itertuples()]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["pop", "sort"]).reset_index(drop=True)


def market_options(e):
    return FOOT if e["sport"] == "football" else BASK


def choices(e, m):
    h, a = e["home"], e["away"]
    return {"1X2": {"H": f"Νίκη {h}", "D": "Ισοπαλία", "A": f"Νίκη {a}"},
            "DC": {"1X": f"{h} ή ισοπαλία", "X2": f"{a} ή ισοπαλία", "12": "Να μη βγει ισοπαλία"},
            "BTTS": {"Y": "Ναι, σκοράρουν και οι δύο", "N": "Όχι"},
            "ML": {"H": f"Νίκη {h}", "A": f"Νίκη {a}"}}[m]


def _bdet(conn, gid):
    r = ve._q(conn, "SELECT details FROM basket_predictions WHERE game_id=? LIMIT 1", (gid,))
    return json.loads(r["details"].iloc[0]) if not r.empty else None


def lines(conn, e, m):
    if m in FIXED_LINES:
        return FIXED_LINES[m]
    d = _bdet(conn, e["event_id"]) or {"total_mean": 160, "margin_mean": 0, "home_pts": 80, "away_pts": 80}
    base = {"TOT": d["total_mean"], "HCP": -d["margin_mean"], "TT_H": d["home_pts"], "TT_A": d["away_pts"]}[m]
    b = float(np.floor(base) + 0.5)
    span = 10 if m in ("TOT", "HCP") else 8
    return [b + k for k in range(-span, span + 1)]


def players(conn, e):
    return ve._q(conn, "SELECT DISTINCT player_id, player_name, team_code FROM basket_prop_predictions "
                       "WHERE game_id=? ORDER BY team_code, player_name", (e["event_id"],))


def prop_lines(conn, e, pid, stat):
    r = ve._q(conn, "SELECT proj_mean FROM basket_prop_predictions WHERE game_id=? AND player_id=? AND stat=? LIMIT 1",
              (e["event_id"], pid, stat))
    b = float(np.floor(r["proj_mean"].iloc[0]) + 0.5) if not r.empty else 5.5
    return [x for x in [b + k for k in range(-6, 7)] if x > 0]


def label(l):
    m, s, L = l["market"], l["sel"], l["line"]

    def ou(what):
        return f"{'Πάνω' if s == 'O' else 'Κάτω'} από {L:g} {what}"

    if m in ("1X2", "DC", "BTTS", "ML"):
        return choices(l, m)[s]
    return {"OU": lambda: ou("γκολ"), "TEAM_H": lambda: ou(f"γκολ {l['home']}"), "TEAM_A": lambda: ou(f"γκολ {l['away']}"),
            "CS": lambda: f"Ακριβές σκορ {s}", "CORNERS": lambda: ou("κόρνερ"), "CARDS": lambda: ou("κίτρινες κάρτες"),
            "SOT": lambda: ou("σουτ στην εστία"), "SHOTS": lambda: ou("σουτ"), "TOT": lambda: ou("πόντους"),
            "TT_H": lambda: ou(f"πόντους {l['home']}"), "TT_A": lambda: ou(f"πόντους {l['away']}"),
            "HCP": lambda: f"{l['home']} {L:+g}" if s == "H" else f"{l['away']} {-L:+g}",
            "PROP": lambda: f"{l['player_name']}: {ou(PROP_STATS[l['stat']].lower())}"}[m]()


def fd_name(conn, code, name):
    teams = ve._q(conn, "SELECT DISTINCT home_team AS t FROM football_matches WHERE competition_code=? AND match_date >= ?",
                  (code, (date.today() - timedelta(days=400)).isoformat()))["t"] if code else []
    if len(teams) == 0:
        return None
    s, best = max((oa._sim(name, x), x) for x in teams)
    return best if s >= 0.85 else None


def dc_fit(conn, code):
    key = (code, date.today().isoformat())
    if key not in _DC:
        train = fm.load_played(conn, code, date.today().isoformat(), fm.TRAIN_DAYS)
        _DC[key] = fm.fit_dixon_coles(train) if len(train) >= fm.MIN_LEAGUE_MATCHES else None
    return _DC[key]


def goal_mask(m, s, L, H, A):
    if m == "1X2":
        return {"H": H > A, "D": H == A, "A": H < A}[s]
    if m == "DC":
        return {"1X": H >= A, "12": H != A, "X2": H <= A}[s]
    if m == "OU":
        return (H + A > L) if s == "O" else (H + A < L)
    if m == "BTTS":
        both = (H > 0) & (A > 0)
        return both if s == "Y" else ~both
    if m == "TEAM_H":
        return (H > L) if s == "O" else (H < L)
    if m == "TEAM_A":
        return (A > L) if s == "O" else (A < L)
    i, j = map(int, s.split("-"))
    return (H == i) & (A == j)


def _matrix(conn, l):
    h, a = fd_name(conn, l["code"], l["home"]), fd_name(conn, l["code"], l["away"])
    fit = dc_fit(conn, l["code"]) if (h and a) else None
    if fit is None or h not in fit.index or a not in fit.index:
        return None
    M = fm.score_matrix(*fit.rates(h, a), fit.rho)
    H, A = np.meshgrid(np.arange(M.shape[0]), np.arange(M.shape[1]), indexing="ij")
    return M, H, A


def leg_prob(conn, l):
    m, s, L = l["market"], l["sel"], float(l["line"])
    if l["sport"] == "football":
        if m in ("1X2", "OU"):
            snap = ve._q(conn, "SELECT * FROM oa_snapshots WHERE event_id=? ORDER BY snapshot_at DESC LIMIT 1", (l["event_id"],))
            if not snap.empty:
                r = snap.iloc[0]
                if m == "1X2":
                    p = ve.devig_power([r["h"], r["d"], r["a"]])
                    if p is not None:
                        return float(p["HDA".index(s)]), "τιμή αγοράς (Pinnacle)"
                elif pd.notna(r["tot_line"]) and abs(float(r["tot_line"]) - L) < 1e-9:
                    p = ve.devig_power([r["over"], r["under"]])
                    if p is not None:
                        return float(p[0 if s == "O" else 1]), "τιμή αγοράς (Pinnacle)"
        if m in cm.STATS:
            h, a = fd_name(conn, l["code"], l["home"]), fd_name(conn, l["code"], l["away"])
            p = cm.prob(conn, l["code"], m, h, a, L, s) if (h and a) else None
            return (p, "μοντέλο BETIQ (στατιστικά ομάδων)") if p is not None else \
                (None, "Δεν υπάρχουν αρκετά στατιστικά για αυτή τη διοργάνωση ή τις ομάδες.")
        mt = _matrix(conn, l)
        if mt is None:
            return None, "Δεν υπάρχουν αρκετά στοιχεία για αυτή τη διοργάνωση ή τις ομάδες."
        M, H, A = mt
        return float(M[goal_mask(m, s, L, H, A)].sum()), "μοντέλο Dixon-Coles"
    import basketball_models as bm
    if m == "PROP":
        r = ve._q(conn, "SELECT details FROM basket_prop_predictions WHERE game_id=? AND player_id=? AND stat=? LIMIT 1",
                  (l["event_id"], l["player_id"], l["stat"]))
        if r.empty:
            return None, "Δεν υπάρχει πρόβλεψη για αυτόν τον παίκτη."
        d = json.loads(r["details"].iloc[0])
        o, pu, u = pp.dist_probs(float(d["mean"]), float(d["ratio"]), L)
        return (o if s == "O" else u), "μοντέλο παικτών BETIQ"
    d = _bdet(conn, l["event_id"])
    if d is None:
        return None, "Δεν υπάρχει πρόβλεψη για αυτόν τον αγώνα."
    if m == "ML":
        o, pu, _ = bm.line_probs(d["margin_mean"], d["sd_margin"], 0)
        ph = o + pu / 2
        return (ph if s == "H" else 1 - ph), "μοντέλο μπάσκετ BETIQ"
    if m == "HCP":
        o, pu, u = bm.line_probs(d["margin_mean"], d["sd_margin"], -L)
        return (o if s == "H" else u), "μοντέλο μπάσκετ BETIQ"
    mean, sd = {"TOT": (d["total_mean"], d["sd_total"]), "TT_H": (d["home_pts"], d["sd_team"]),
                "TT_A": (d["away_pts"], d["sd_team"])}[m]
    o, pu, u = bm.line_probs(mean, sd, L)
    return (o if s == "O" else u), "μοντέλο μπάσκετ BETIQ"


def difficulty(p):
    if p >= 0.5:
        return "🟢 Εύκολο"
    if p >= 0.25:
        return "🟡 Μέτριο"
    if p >= 0.08:
        return "🟠 Δύσκολο"
    if p >= 0.02:
        return "🔴 Πολύ δύσκολο"
    return "⚫ Σχεδόν απίθανο"


def combine(conn, legs):
    notes, p = [], 1.0
    groups = {}
    for l in legs:
        groups.setdefault(l["key"], []).append(l)
    approx = "επιλογές από τον ίδιο αγώνα επηρεάζουν η μία την άλλη — ο υπολογισμός είναι κατά προσέγγιση."
    for g in groups.values():
        if len(g) == 1:
            p *= g[0]["p"]
            continue
        name = g[0]["match"]
        if g[0]["sport"] == "football":
            goals = [l for l in g if l["market"] in GOAL]
            rest = [l for l in g if l["market"] not in GOAL]
            pj = None
            if len(goals) >= 2:
                mt = _matrix(conn, goals[0])
                if mt is not None:
                    M, H, A = mt
                    mask = np.ones_like(M, bool)
                    for l in goals:
                        mask &= goal_mask(l["market"], l["sel"], float(l["line"]), H, A)
                    pj = float(M[mask].sum())
                    if pj == 0:
                        notes.append(f"{name}: οι επιλογές αλληλοαναιρούνται — αυτός ο συνδυασμός δεν μπορεί να πιάσει.")
                else:
                    notes.append(f"{name}: {approx}")
            if pj is None:
                pj = float(np.prod([l["p"] for l in goals])) if goals else 1.0
            p *= pj * float(np.prod([l["p"] for l in rest])) if rest else pj
            if rest and (goals or len(rest) >= 2):
                notes.append(f"{name}: {approx}")
        else:
            mk = [l["market"] for l in g]
            p *= float(np.prod([l["p"] for l in g]))
            simple = set(mk) <= {"ML", "HCP", "TOT"} and sum(x in ("ML", "HCP") for x in mk) <= 1 and mk.count("TOT") <= 1
            if not simple:
                notes.append(f"{name}: {approx}")
    return dict(p=p, difficulty=difficulty(p), notes=list(dict.fromkeys(notes)))
