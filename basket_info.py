"""BETIQ — πληροφορίες αγώνα EuroLeague από τα επίσημα δεδομένα (box scores) και σύνδεση με The Odds API."""
import json
from datetime import timedelta

import numpy as np
import pandas as pd

import odds_api as oa
import value_engine as ve


def pretty(n):
    n = str(n)
    if "," in n:
        last, first = [x.strip() for x in n.split(",", 1)]
        n = f"{first} {last}"
    return n.title()


def link_game(conn, event_id, home, away, commence):
    """Αγώνας The Odds API → αγώνας EuroLeague (ίδια ημέρα ±1, ομοιότητα ονομάτων). Αποθηκεύει τη σύνδεση."""
    cur = ve._q(conn, "SELECT fd_match_id FROM oa_events WHERE event_id=?", (event_id,))
    gid = cur.iloc[0, 0] if not cur.empty else None
    if not (isinstance(gid, str) and gid):
        d0 = pd.Timestamp(commence).tz_convert("Europe/Athens").date()
        g = ve._q(conn, "SELECT game_id, home_team, away_team FROM basket_games WHERE competition='E' AND game_date BETWEEN ? AND ?",
                  ((d0 - timedelta(days=1)).isoformat(), (d0 + timedelta(days=1)).isoformat()))
        if g.empty:
            return None
        sc = np.array([oa._sim(home, h) + oa._sim(away, a) for h, a in zip(g["home_team"], g["away_team"])])
        o = np.argsort(sc)[::-1]
        second = sc[o[1]] if len(sc) > 1 else 0.0
        if sc[o[0]] < 0.9 or sc[o[0]] - second < 0.25:
            return None
        gid = g["game_id"].iloc[o[0]]
        with conn:
            conn.execute("UPDATE oa_events SET fd_match_id=? WHERE event_id=?", (gid, event_id))
    r = ve._q(conn, "SELECT * FROM basket_games WHERE game_id=?", (gid,))
    return r.iloc[0].to_dict() if not r.empty else None


def link_all(conn):
    ev = ve._q(conn, "SELECT event_id, home_team, away_team, commence_time FROM oa_events WHERE fd_code='EL' AND fd_match_id IS NULL")
    return sum(link_game(conn, *r) is not None for r in ev.itertuples(index=False))


def _team_games(conn, comp, season):
    tg = ve._q(conn, """SELECT t.*, g.game_date, g.home_code, g.away_code, g.home_team, g.away_team
                        FROM basket_team_games t JOIN basket_games g USING (game_id)
                        WHERE t.competition=? AND t.season=?""", (comp, season))
    if tg.empty:
        return tg
    tg["code"] = np.where(tg["is_home"] == 1, tg["home_code"], tg["away_code"])
    tg["opp_name"] = np.where(tg["is_home"] == 1, tg["away_team"], tg["home_team"])
    return tg


def team_summary(conn, comp, season, code):
    tg = _team_games(conn, comp, season)
    me = tg[tg["code"] == code].sort_values("game_date", ascending=False) if not tg.empty else tg
    if me.empty:
        return None
    w = int((me["pts"] > me["opp_pts"]).sum())
    form = [f"{'✅' if r.pts > r.opp_pts else '❌'} {int(r.pts)}-{int(r.opp_pts)} {'εντός' if r.is_home == 1 else 'εκτός'} με {r.opp_name}"
            for r in me.head(5).itertuples()]
    agg = tg.groupby("code").agg(pts=("pts", "sum"), opp=("opp_pts", "sum"), poss=("pace", "sum"), n=("game_id", "count"))
    agg["ortg"], agg["drtg"] = 100 * agg["pts"] / agg["poss"], 100 * agg["opp"] / agg["poss"]
    ro, rd, nt = int(agg["ortg"].rank(ascending=False)[code]), int(agg["drtg"].rank()[code]), len(agg)
    h, a = me[me["is_home"] == 1], me[me["is_home"] == 0]
    f = lambda x: f"{x:.1f}" if pd.notna(x) else "—"
    table = pd.DataFrame({"Στοιχείο": [
        "Πόντοι που βάζει ανά αγώνα", "Πόντοι που δέχεται ανά αγώνα", "Πόντοι που βάζει: στην έδρα του / εκτός",
        "Πόντοι που δέχεται: στην έδρα του / εκτός", "Ρυθμός (κατοχές ανά αγώνα)", "Επίθεση: πόντοι ανά 100 κατοχές",
        "Άμυνα: πόντοι που δέχεται ανά 100 κατοχές", "Τρίποντα ανά αγώνα", "Ριμπάουντ ανά αγώνα", "Ασίστ ανά αγώνα",
        "Λάθη ανά αγώνα"], "Τιμή": [
        f(me["pts"].mean()), f(me["opp_pts"].mean()), f"{f(h['pts'].mean())} / {f(a['pts'].mean())}",
        f"{f(h['opp_pts'].mean())} / {f(a['opp_pts'].mean())}", f(agg.at[code, "poss"] / agg.at[code, "n"]),
        f"{agg.at[code, 'ortg']:.1f} ({ro}η από {nt})", f"{agg.at[code, 'drtg']:.1f} ({rd}η από {nt})",
        f(me["fg3m"].mean()), f((me["oreb"] + me["dreb"]).mean()), f(me["ast"].mean()), f(me["tov"].mean())]})
    return dict(w=w, l=len(me) - w, form=form, table=table)


def _team_box(conn, comp, season, code):
    b = ve._q(conn, """SELECT b.*, g.game_date, g.home_code, g.away_code FROM basket_player_box b JOIN basket_games g USING (game_id)
                       WHERE b.competition=? AND b.season=?""", (comp, season))
    if b.empty:
        return b
    return b[((b["is_home"] == 1) & (b["home_code"] == code)) | ((b["is_home"] == 0) & (b["away_code"] == code))]


def top_players(conn, comp, season, code, n=8):
    b = _team_box(conn, comp, season, code)
    if b.empty:
        return pd.DataFrame()
    last5 = b.drop_duplicates("game_id").sort_values("game_date", ascending=False)["game_id"].head(5)
    s = b[b["game_id"].isin(last5) & (b["minutes"] > 0)]
    g = s.groupby("player_name").agg(Αγώνες=("game_id", "nunique"), Λεπτά=("minutes", "mean"), Πόντοι=("pts", "mean"),
                                     Ριμπάουντ=("reb", "mean"), Ασίστ=("ast", "mean"), Τρίποντα=("fg3m", "mean"))
    g = g.sort_values("Λεπτά", ascending=False).head(n).round(1).reset_index()
    g.insert(0, "Παίκτης", g.pop("player_name").map(pretty))
    return g


def absences(conn, comp, season, code):
    b = _team_box(conn, comp, season, code)
    if b.empty:
        return []
    last = b.sort_values("game_date")["game_id"].iloc[-1]
    avg = b[b["minutes"] > 0].groupby("player_id").agg(m=("minutes", "mean"), name=("player_name", "last"))
    played = set(b[(b["game_id"] == last) & (b["minutes"] > 0)]["player_id"])
    return [pretty(r["name"]) for pid, r in avg[avg["m"] >= 15].iterrows() if pid not in played]


def h2h(conn, comp, a, b):
    g = ve._q(conn, "SELECT game_date, home_team, away_team, home_score, away_score FROM basket_games WHERE competition=? "
                    "AND played=1 AND ((home_code=? AND away_code=?) OR (home_code=? AND away_code=?)) ORDER BY game_date DESC LIMIT 6",
              (comp, a, b, b, a))
    if g.empty:
        return g
    return pd.DataFrame({"Ημερομηνία": g["game_date"], "Αγώνας": g["home_team"] + " - " + g["away_team"],
                         "Σκορ": [f"{int(x)}-{int(y)}" for x, y in zip(g["home_score"], g["away_score"])]})


def prediction(conn, game_id):
    r = ve._q(conn, "SELECT prob, details FROM basket_predictions WHERE game_id=? AND market='ML' AND selection='H' LIMIT 1", (game_id,))
    if r.empty:
        return None
    d = json.loads(r["details"].iloc[0])
    return dict(p_home=float(r["prob"].iloc[0]), home_pts=d["home_pts"], away_pts=d["away_pts"])
