import os
import sys
import tempfile

import numpy as np
import pandas as pd

import recommend as rc
import storage
import value_engine as ve


def ts(h):
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    c = {}
    d = storage.connect(os.path.join(tempfile.mkdtemp(), "d.db"))
    rc._init(d)
    storage.upsert(d, "oa_events", pd.DataFrame([
        dict(event_id="b1", sport_key="basketball_euroleague", fd_code="EL", commence_time=ts(24), home_team="Olympiacos", away_team="Real Madrid", fetched_at="x"),
        dict(event_id="f1", sport_key="soccer_epl", fd_code="E0", commence_time=ts(30), home_team="A", away_team="B", fetched_at="x"),
        dict(event_id="f2", sport_key="soccer_greece_super_league", fd_code="G1", commence_time=ts(40), home_team="C", away_team="D", fetched_at="x")]), ["event_id"])
    storage.upsert(d, "oa_snapshots", pd.DataFrame([
        dict(event_id="b1", snapshot_at=ts(-1), h=1.80, d=np.nan, a=2.10, tot_line=160.5, over=1.90, under=1.90),
        dict(event_id="f1", snapshot_at=ts(-1), h=2.0, d=3.6, a=3.9, tot_line=2.5, over=1.95, under=1.95),
        dict(event_id="f2", snapshot_at=ts(-1), h=1.5, d=4.2, a=7.0, tot_line=2.5, over=2.0, under=1.85)]), ["event_id", "snapshot_at"])
    storage.upsert(d, "oa_book_snapshots", pd.DataFrame([
        dict(event_id="b1", bookmaker="betano_uk", title="Betano (UK)", snapshot_at=ts(-1), h=1.95, a=1.85, tot_line=160.5, over=1.85, under=1.85),
        dict(event_id="f1", bookmaker="betano_uk", title="Betano (UK)", snapshot_at=ts(-1), h=1.95, d=3.4, a=3.6, tot_line=2.5, over=1.85, under=1.9),
        dict(event_id="f1", bookmaker="unibet_uk", title="Unibet (UK)", snapshot_at=ts(-1), h=2.04, d=3.4, a=3.6, tot_line=2.5, over=1.88, under=1.85),
        dict(event_id="f2", bookmaker="betano_uk", title="Betano (UK)", snapshot_at=ts(-1), h=1.48, d=4.0, a=6.5, tot_line=2.5, over=1.95, under=1.8)]),
        ["event_id", "bookmaker", "snapshot_at"])
    df = rc.selections(d)
    stx, nov, near = rc.opportunities(df)
    c["EuroLeague first (popularity order)"] = df["league"].iloc[0] == "EL"
    c["EuroLeague 2-way: home win is a Stoiximan opportunity"] = list(stx["label"]) == ["Νίκη Olympiacos"]
    c["near-opportunity list filled"] = not near.empty and "Νίκη A" in set(near["label"])
    cands = rc.parlay_candidates(df)
    pl = rc.build_parlay(cands, 2.0)
    c["parlay reaches target, one leg per match"] = pl is not None and pl["odds"] >= 2.0 and pl["legs"]["event_id"].is_unique
    c["parlay probability = product"] = abs(pl["p"] - float(np.prod(pl["legs"]["p"]))) < 1e-12
    rc.log_current(d)
    with d:
        d.execute("UPDATE rec_log SET commence_time=?", (ts(-5),))
    storage.upsert(d, "oa_scores", pd.DataFrame([dict(event_id="b1", home_score=85, away_score=80, completed=1, updated_at="x"),
                                                 dict(event_id="f1", home_score=1, away_score=0, completed=1, updated_at="x"),
                                                 dict(event_id="f2", home_score=2, away_score=0, completed=1, updated_at="x")]), ["event_id"])
    rc.settle(d)
    r = pd.read_sql_query("SELECT * FROM rec_log", d)
    c["EuroLeague recommendation settled from scores"] = (r[r["event_id"] == "b1"]["status"] == "won").all()
    p = pd.read_sql_query("SELECT * FROM parlay_log", d)
    c["parlays logged and settled"] = len(p) >= 1 and (p["status"] != "open").all()
    for k, ok in c.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
