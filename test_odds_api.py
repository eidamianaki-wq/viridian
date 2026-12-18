import os
import sys
import tempfile

import pandas as pd

import odds_api as oa
import storage


def main():
    c = {}
    js = [{"id": "e1", "commence_time": "2099-01-01T15:00:00Z", "home_team": "Manchester City",
           "away_team": "Nottingham Forest", "bookmakers": [{"key": "pinnacle", "last_update": "2098-12-31T10:00:00Z",
           "markets": [{"key": "h2h", "outcomes": [{"name": "Manchester City", "price": 1.3},
                                                   {"name": "Nottingham Forest", "price": 10.0},
                                                   {"name": "Draw", "price": 6.0}]},
                       {"key": "totals", "outcomes": [{"name": "Over", "price": 1.8, "point": 3.0},
                                                      {"name": "Under", "price": 2.05, "point": 3.0}]}]}]},
          {"id": "e2", "commence_time": "2099-01-01T19:45:00Z", "home_team": "AC Milan", "away_team": "Inter Milan",
           "bookmakers": []},
          {"id": "e3", "commence_time": "2099-01-01T20:00:00Z", "home_team": "Real Madrid", "away_team": "Barcelona",
           "bookmakers": []}]
    ev, sn = oa.parse_odds(js, "E0", "soccer_epl", "x")
    r = sn.iloc[0]
    c["parse 1X2 (home/draw/away)"] = (r["h"], r["d"], r["a"]) == (1.3, 6.0, 10.0)
    c["parse totals line"] = r["tot_line"] == 3.0 and r["over"] == 1.8 and r["under"] == 2.05
    c["event without Pinnacle -> no snapshot"] = len(sn) == 1 and len(ev) == 3
    c["key never in error messages"] = "SECRET" not in oa._safe("401 for url ...apiKey=SECRET", "SECRET")
    d = storage.connect(os.path.join(tempfile.mkdtemp(), "d.db"))
    with d:
        d.executescript(oa.DDL)
    ev.loc[ev["event_id"] == "e2", "fd_code"] = "I1"
    ev.loc[ev["event_id"] == "e3", "fd_code"] = "SP1"
    storage.upsert(d, "oa_events", ev, ["event_id"])
    base = dict(source_id="t", match_date="2099-01-01", status="scheduled", fetched_at="x")
    storage.upsert(d, "football_matches", pd.DataFrame([
        dict(base, match_id="m1", competition_code="E0", home_team="Man City", away_team="Nott'm Forest"),
        dict(base, match_id="m0", competition_code="E0", home_team="Man United", away_team="Arsenal"),
        dict(base, match_id="m2", competition_code="I1", home_team="Milan", away_team="Inter")]), ["match_id"])
    n = oa.link_events(d)
    links = dict(d.execute("SELECT event_id, fd_match_id FROM oa_events").fetchall())
    c["link Man City - Nott'm Forest"] = links.get("e1") == "m1"
    c["link AC Milan - Inter Milan"] = links.get("e2") == "m2"
    c["no fake link when no match exists"] = links.get("e3") is None and n == 2
    for k, ok in c.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
