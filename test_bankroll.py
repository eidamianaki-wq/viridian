import json
import os
import sys
import tempfile

TMP = tempfile.mkdtemp()
os.environ["BETIQ_USER_DB"] = os.path.join(TMP, "user.db")

import pandas as pd

import bankroll as bk
import storage
import value_engine as ve


def main():
    c = {}
    d = storage.connect(os.path.join(TMP, "data.db"))
    u = ve.connect_user()
    base = dict(source_id="t", competition_code="TST", match_date="2020-01-01", status="played", fetched_at="x")
    storage.upsert(d, "football_matches", pd.DataFrame([
        dict(base, match_id="T2", home_team="C", away_team="D", home_goals=1, away_goals=1, ht_home_goals=0, ht_away_goals=0),
        dict(base, match_id="T3", home_team="E", away_team="F", home_goals=2, away_goals=1, ht_home_goals=1, ht_away_goals=0)]),
        ["match_id"])
    storage.upsert(d, "football_odds_hist", pd.DataFrame([dict(match_id="T3", psc_h=1.90, psc_d=3.80, psc_a=4.20,
                                                               fetched_at="x")]), ["match_id"])
    storage.upsert(d, "basket_games", pd.DataFrame([dict(game_id="G1", competition="E", season=2099, gamecode=1,
                                                         game_date="2020-01-01", home_code="AAA", away_code="BBB",
                                                         home_score=80, away_score=75, played=1, source_id="t",
                                                         fetched_at="x")]), ["game_id"])
    st = bk.state(u, "real")
    c["Strong: 1/4 Kelly capped at 2% of 50 EUR"] = abs(bk.suggest_stake(0.55, 0.0, 2.0, st)[0] - 1.0) < 1e-9
    c["Potential: no real stake"] = bk.suggest_stake(0.55, 0.0, 2.0, st, "Potential Value")[0] == 0.0
    c["no stake without positive EV"] = bk.suggest_stake(0.45, 0.0, 2.0, st)[0] == 0.0
    for _ in range(5):
        bk.place_bet(u, "real", 2.0, 1.0, sport="football", event_id="T3", market="1X2", selection="H", line=0,
                     model="market_ref_pinnacle")
    try:
        bk.place_bet(u, "real", 2.0, 0.5, sport="football", event_id="T3", market="1X2", selection="H", line=0)
        capped = False
    except ValueError:
        capped = True
    c["daily cap 5 EUR enforced"] = capped
    c["no suggestion when daily cap exhausted"] = bk.suggest_stake(0.6, 0.0, 2.0, bk.state(u, "real"))[0] == 0.0
    bk.place_bet(u, "paper", 1.8, 1.0, sport="football", event_id="T2", market="DNB", selection="H", line=0)
    bk.place_bet(u, "paper", 1.9, 1.0, sport="football", event_id="T2", market="AH", selection="H", line=-0.25)
    bk.place_bet(u, "paper", 1.9, 1.0, sport="football", event_id="T3", market="OU", selection="O", line=2.5)
    bk.place_bet(u, "paper", 1.9, 1.0, sport="props", event_id="G1", market="PTS", selection="O", line=10.5, player_id="P1")
    bk.place_bet(u, "paper", 1.9, 1.0, sport="basketball", event_id="G1", market="HCP", selection="H", line=-5.0)
    legs = [dict(sport="football", event_id="T3", market="1X2", selection="H", line=0, odds=2.0),
            dict(sport="basketball", event_id="G1", market="ML", selection="H", line=0, odds=1.5)]
    bk.place_bet(u, "paper", 3.0, 1.0, sport="combo", event_id="COMBO", market="COMBO", selection="-",
                 combo_legs=json.dumps(legs))
    n = bk.settle_open(u, d)
    b = ve._q(u, "SELECT * FROM bets ORDER BY bet_id")
    real, paper = b[b["kind"] == "real"], b[b["kind"] == "paper"].reset_index(drop=True)
    c["all 11 bets settled"] = n == 11
    c["1X2 win pays odds"] = all(abs(x - 2.0) < 1e-9 for x in real["return_amount"])
    c["DNB draw -> void"] = paper.loc[0, "status"] == "void" and abs(paper.loc[0, "return_amount"] - 1) < 1e-9
    c["AH -0.25 draw -> half lost"] = paper.loc[1, "status"] == "half_lost" and abs(paper.loc[1, "return_amount"] - 0.5) < 1e-9
    c["Over 2.5 with 3 goals wins"] = abs(paper.loc[2, "return_amount"] - 1.9) < 1e-9
    c["prop, player did not play -> void"] = paper.loc[3, "status"] == "void"
    c["handicap push -> void"] = paper.loc[4, "status"] == "void"
    c["combo win = product of legs"] = abs(paper.loc[5, "return_amount"] - 3.0) < 1e-9
    pcl = ve.devig_power([1.90, 3.80, 4.20])[0]
    c["CLV vs Pinnacle closing"] = abs(real.iloc[0]["clv"] - (2.0 * pcl - 1)) < 1e-9
    c["max drawdown"] = abs(bk.max_drawdown(10, [1, -2, -1, 3])[0] - 3) < 1e-9
    s, _ = bk.stats(u, "real")
    c["P/L and yield"] = abs(s["pl"] - 5.0) < 1e-9 and abs(s["yield_"] - 1.0) < 1e-9
    c["CSV import skips duplicates"] = bk.import_csv(u, "bets", bk.export_csv(u, "bets")) == 0 and \
        len(ve._q(u, "SELECT * FROM bets")) == len(b)
    try:
        bk.set_setting(u, "max_stake_pct", 0.2)
        guard = False
    except ValueError:
        guard = True
    c["settings guard: max 5% per bet"] = guard
    for k, ok in c.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
