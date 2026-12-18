"""BETIQ — κόρνερ, κίτρινες κάρτες, σουτ, σουτ στην εστία.
Αναμενόμενα ανά ομάδα (εντός/εκτός, επίθεση/άμυνα) με συρρίκνωση προς τον μέσο όρο της λίγκας.
Κατανομή αρνητική διωνυμική με διασπορά από τη λίγκα. Μοντέλο ΜΗ επαληθευμένο έναντι αγοράς.
"""
from datetime import date, timedelta

import player_props as pp
import value_engine as ve

STATS = {"CORNERS": ("home_corners", "away_corners"), "CARDS": ("home_yellow", "away_yellow"),
         "SOT": ("home_sot", "away_sot"), "SHOTS": ("home_shots", "away_shots")}
K = 8
_CACHE = {}


def fit(conn, code, stat, days=400):
    key = (code, stat, date.today().isoformat())
    if key in _CACHE:
        return _CACHE[key]
    hc, ac = STATS[stat]
    m = ve._q(conn, f"SELECT home_team, away_team, {hc} AS hv, {ac} AS av FROM football_matches WHERE "
                    f"competition_code=? AND status='played' AND match_date >= ? AND {hc} IS NOT NULL AND {ac} IS NOT NULL",
              (code, (date.today() - timedelta(days=days)).isoformat()))
    if len(m) < 80:
        _CACHE[key] = None
        return None
    mh, ma = m["hv"].mean(), m["av"].mean()

    def rate(g, col, mu):
        return (g[col].sum() + K * mu) / (len(g) + K) / mu

    teams = {}
    for t in set(m["home_team"]) | set(m["away_team"]):
        hm, am = m[m["home_team"] == t], m[m["away_team"] == t]
        teams[t] = dict(att_h=rate(hm, "hv", mh), def_h=rate(hm, "av", ma), att_a=rate(am, "av", ma), def_a=rate(am, "hv", mh))
    tot = m["hv"] + m["av"]
    res = dict(mh=mh, ma=ma, teams=teams, ratio=max(1.0, float(tot.var() / tot.mean())), n=len(m))
    _CACHE[key] = res
    return res


def prob(conn, code, stat, home, away, line, sel):
    f = fit(conn, code, stat)
    if f is None or home not in f["teams"] or away not in f["teams"]:
        return None
    th, ta = f["teams"][home], f["teams"][away]
    mean = f["mh"] * th["att_h"] * ta["def_a"] + f["ma"] * ta["att_a"] * th["def_h"]
    o, pu, u = pp.dist_probs(mean, f["ratio"], line)
    return o if sel == "O" else u
