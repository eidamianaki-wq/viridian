import time
import numpy as np
import storage, crests, ui_data as ud, slips as sl

conn = storage.connect()
t = time.time()
data = ud.build_all(conn)
print(f"Αγώνες: {len(data['events'])} · επιλογές: {sum(len(v) for v in data['opts'].values())} · χρόνος {time.time() - t:.0f}s")
teams = sorted({(e["sport"], e[s]) for e in data["events"] for s in ("home", "away")})
crests.ensure(conn, teams)
urls = crests.all_urls(conn)
found = [t for t in teams if t in urls]
print(f"Σήματα: βρέθηκαν {len(found)} από {len(teams)} (οι υπόλοιπες με αρχικά)")
for s, n in teams:
    if (s, n) not in urls:
        print("   χωρίς σήμα:", n)
print("Παραδείγματα:", [f"{n}: {urls[(s, n)][:60]}…" for s, n in found[:3]])
print("Ευκαιρίες:", len(ud.opportunities(data)), "· κοντά:", len(ud.near_list(data)))
for r in ud.ready_slips(data):
    print(f"  {r['name']}: {len(r['legs'])} επιλογές, απόδοση {r['odds']:.2f}, πιθανότητα {r['p']:.1%}")
fb = next(e for e in data["events"] if e["sport"] == "football")
os_ = {(o["market"], o["sel"], o["line"]): o for o in data["opts"][fb["event_id"]]}
h, cs01 = os_.get(("1X2", "H", 0.0)), os_.get(("CS", "0-1", 0.0))
ov = os_.get(("OU", "O", 2.5))
if h and cs01:
    P, _ = ud.slip_prob(conn, [h, cs01])
    print(("PASS" if P == 0 else "FAIL") + "  νίκη γηπεδούχου + σκορ 0-1 = αδύνατο")
if h and ov:
    P, ap = ud.slip_prob(conn, [h, ov])
    print(("PASS" if 0 < P <= min(h["p"], ov["p"]) else "FAIL") + f"  νίκη + πάνω 2.5 στον ίδιο αγώνα = {P:.1%} (χωριστά {h['p']:.0%} × {ov['p']:.0%})")
sid = sl.save(conn, "test", [h], h["p"], 1.0)
print(("PASS" if any(r["id"] == sid for r in sl.rows(conn)) else "FAIL") + "  αποθήκευση δελτίου")
sl.delete(conn, sid)
print(("PASS" if not any(r["id"] == sid for r in sl.rows(conn)) else "FAIL") + "  διαγραφή δελτίου")
