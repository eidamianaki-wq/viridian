import sys

import storage
import builder as bl


def main():
    c = {}
    conn = storage.connect()
    ev = bl.events(conn, days=4)
    c["events: football and basketball"] = (not ev.empty) and (ev["sport"] == "football").any() and (ev["sport"] == "basketball").any()
    fe = ev[(ev["sport"] == "football") & ev["code"].isin(["E0", "SP1", "I1", "D1", "G1"])]
    if not fe.empty:
        e = fe.iloc[0].to_dict()
        mk = lambda m, s, L=0.0: {**e, "market": m, "sel": s, "line": L, "player_id": None, "player_name": None, "stat": None}
        ps = [bl.leg_prob(conn, mk("1X2", s))[0] for s in "HDA"]
        c["1X2 probabilities sum to 1"] = all(x is not None for x in ps) and abs(sum(ps) - 1) < 1e-6
        co = bl.leg_prob(conn, mk("CORNERS", "O", 9.5))[0]
        cu = bl.leg_prob(conn, mk("CORNERS", "U", 9.5))[0]
        c["corners Over+Under = 1"] = co is not None and abs(co + cu - 1) < 1e-9
        legs = []
        for m, s, L in (("1X2", "H", 0.0), ("CS", "0-1", 0.0)):
            l = mk(m, s, L)
            l["p"] = bl.leg_prob(conn, l)[0]
            legs.append(l)
        c["home win + 0-1 score = impossible"] = bl.combine(conn, legs)["p"] == 0
        a, b = mk("OU", "O", 2.5), mk("BTTS", "Y")
        a["p"], b["p"] = bl.leg_prob(conn, a)[0], bl.leg_prob(conn, b)[0]
        j = bl.combine(conn, [a, b])["p"]
        c["Over 2.5 + both score: joint <= each"] = 0 < j <= min(a["p"], b["p"]) + 1e-9
    be = ev[ev["sport"] == "basketball"]
    if not be.empty:
        e = be.iloc[0].to_dict()
        mk = lambda m, s, L=0.0, **k: {**e, "market": m, "sel": s, "line": L, "player_id": None, "player_name": None, "stat": None, **k}
        h, a = bl.leg_prob(conn, mk("ML", "H"))[0], bl.leg_prob(conn, mk("ML", "A"))[0]
        c["basketball winner sums to 1"] = h is not None and abs(h + a - 1) < 1e-9
        pl = bl.players(conn, e)
        if not pl.empty:
            pp_ = bl.leg_prob(conn, mk("PROP", "O", 1.5, player_id=pl.iloc[0]["player_id"], player_name=pl.iloc[0]["player_name"], stat="3PM"))[0]
            c["player 3-pointers probability"] = pp_ is not None and 0 < pp_ < 1
    c["difficulty labels"] = bl.difficulty(0.6).startswith("🟢") and bl.difficulty(0.01).startswith("⚫")
    for k, ok in c.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
