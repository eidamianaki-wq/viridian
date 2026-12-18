import os
import sys
import tempfile

TMP = tempfile.mkdtemp()
os.environ["BETIQ_USER_DB"] = os.path.join(TMP, "user.db")

import numpy as np
import pandas as pd

import combination_engine as ce
import football_models as fm
import storage
import value_engine as ve
from data_collector import MARKET_REF_DDL


def ts(hours_ago):
    return (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    c = {}
    p = ve.devig_power([1.5, 4.0, 7.0])
    q = np.array([1 / 1.5, 1 / 4, 1 / 7])
    prop = q / q.sum()
    c["power de-vig sums to 1"] = abs(p.sum() - 1) < 1e-9
    c["power: less on longshot, more on favourite"] = p[2] < prop[2] and p[0] > prop[0]
    c["rejected source -> analysis only"] = ve.classify(0.2, 0.1, 2.0, True, "rejected", "Μέτρια", 0.02) == "Μόνο ανάλυση"
    c["odds above 5 -> No Value"] = ve.classify(0.2, 0.1, 6.0, True, "validated", "Μέτρια", 0.02) == "No Value"
    c["pending source -> at most Potential"] = ve.classify(0.06, 0.03, 2.0, True, "pending", "—", 0.02) == "Potential Value"
    c["validated + conservative EV>=0 -> Strong"] = ve.classify(0.06, 0.01, 2.0, True, "validated", "—", 0.02) == "Strong Value"
    c["below threshold -> No Value"] = ve.classify(0.01, 0.0, 2.0, True, "validated", "—", 0.02) == "No Value"
    c["negative EV -> Negative Value"] = ve.classify(-0.01, -0.02, 2.0, True, "validated", "—", 0.02) == "Negative Value"

    d = storage.connect(os.path.join(TMP, "data.db"))
    d.executescript(fm.DDL)
    with d:
        d.execute(MARKET_REF_DDL)
    storage.upsert(d, "football_matches", pd.DataFrame([
        dict(match_id=m, source_id="test", competition_code="TST", match_date="2099-01-01", home_team=h,
             away_team=a, status="scheduled", fetched_at="x") for m, h, a in [("T1", "A", "B"), ("T2", "C", "D")]]),
        ["match_id"])
    storage.upsert(d, "football_market_ref", pd.DataFrame([
        dict(match_id="T1", snapshot_at=ts(6), ps_h=2.00, ps_d=3.60, ps_a=3.90, ps_o25=1.95, ps_u25=1.95),
        dict(match_id="T2", snapshot_at=ts(72), ps_h=2.00, ps_d=3.60, ps_a=3.90)]), ["match_id", "snapshot_at"])
    storage.upsert(d, "football_predictions", pd.DataFrame([dict(
        match_id="T1", model="dixon_coles_v1", market="BTTS", selection="Y", line=0.0, prob=0.60, prob_low=0.55,
        prob_high=0.65, fair_odds=1 / 0.6, confidence="Μέτρια", n_train=500, data_asof="x", created_at="x",
        details='{"lambda":1.5,"mu":1.2}')]), ["match_id", "model", "market", "selection", "line"])
    u = ve.connect_user()
    e1 = ve.add_odds(u, "football", "T1", "1X2", "H", 2.15, event_date="2099-01-01")
    ve.add_odds(u, "football", "T1", "1X2", "D", 3.40, event_date="2099-01-01")
    ve.add_odds(u, "football", "T1", "1X2", "A", 3.60, event_date="2099-01-01")
    e2 = ve.add_odds(u, "football", "T1", "BTTS", "Y", 1.90, event_date="2099-01-01")
    e3 = ve.add_odds(u, "football", "T1", "OU", "O", 2.60, line=3.5, event_date="2099-01-01")
    e4 = ve.add_odds(u, "football", "T2", "1X2", "H", 2.15, event_date="2099-01-01")
    df = ve.evaluate_all(u, d).set_index("entry_id")
    ph = ve.devig_power([2.0, 3.6, 3.9])[0]
    r = df.loc[e1]
    c["EV from Pinnacle fair price"] = r["source"] == "market_ref_pinnacle" and abs(r["ev"] - (ph * 2.15 - 1)) < 1e-9
    c["fresh reference -> Potential (pending)"] = r["value_class"] == ("Potential Value" if ph * 2.15 - 1 >= 0.02 else "No Value")
    inv = 1 / 2.15 + 1 / 3.4 + 1 / 3.6
    c["bookmaker margin"] = abs(r["margin"] - (inv - 1)) < 1e-9
    c["Dixon-Coles market -> analysis only"] = df.loc[e2, "value_class"] == "Μόνο ανάλυση"
    c["line without source -> no prediction"] = df.loc[e3, "value_class"] == "Χωρίς πρόβλεψη"
    c["stale reference flagged"] = "παλιά" in df.loc[e4, "warnings"]
    c["default bookmaker Novibet"] = r["bookmaker"] == "Novibet"

    rows = [(f"2026-01-{(i % 28) + 1:02d}T10:00:00+02:00", "paper", 2.0, 1.0, "market_ref_pinnacle", "won", 2.0,
             0.03 + 0.01 * np.sin(i)) for i in range(120)]
    with u:
        u.executemany("INSERT INTO bets (created_at, kind, odds, stake, model, status, return_amount, clv) "
                      "VALUES (?,?,?,?,?,?,?,?)", rows)
    c["positive CLV over 100+ bets -> validated"] = ve.source_status("market_ref_pinnacle", u)[0] == "validated"

    leg = lambda ev, p, o, cls="Potential Value": dict(event_id=ev, p_eff=p, p_cons=np.nan, push=0.0, odds=o,
                                                       value_class=cls, competition="X", event_date="2099-01-01")
    c["same-event combo blocked"] = not ce.build_combo([leg("A", 0.5, 2.2), leg("A", 0.5, 2.2)])["ok"]
    c2 = ce.build_combo([leg("A", 0.5, 2.2), leg("B", 0.5, 2.2)])
    c["combo EV = product"] = c2["ok"] and abs(c2["ev"] - 0.21) < 1e-9 and abs(c2["p_all"] - 0.25) < 1e-9
    c["combo with analysis-only leg blocked"] = not ce.build_combo([leg("A", 0.5, 2.2), leg("B", 0.5, 2.2, "Μόνο ανάλυση")])["ok"]

    for k, ok in c.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
