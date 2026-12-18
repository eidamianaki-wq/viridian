import sqlite3
import numpy as np
import storage, crests, ui_data as ud, paper, predictions as pr

conn = storage.connect()
data = ud.build_all(conn)
teams = sorted({(e["sport"], e[s]) for e in data["events"] for s in ("home", "away")})
crests.ensure(conn, teams)
urls = crests.all_urls(conn)
miss = [n for s, n in teams if (s, n) not in urls]
print(f"Σήματα: βρέθηκαν {len(teams) - len(miss)} από {len(teams)}")
if miss:
    print("   χωρίς σήμα (θα δείχνουν αρχικά):", ", ".join(miss[:25]))
print("Εικονικά στοιχήματα που καταγράφηκαν τώρα:", paper.log(conn, data))
print("Έλεγχος ανοιχτών:", paper.settle(conn))
s = paper.stats(conn)
print(f"Εικονικό ταμείο: {s['n']} κλειστά, {s['open']} ανοιχτά, υπόλοιπο €{s['balance']:.2f}, ετυμηγορία: {s['verdict']}")

# συνθετικοί έλεγχοι σε προσωρινή βάση (δεν αγγίζουν τα δεδομένα σου)
m = sqlite3.connect(":memory:")
paper.init(m)
rng = np.random.default_rng(1)
for k in range(120):
    w = rng.random() < 0.5
    m.execute("INSERT INTO paper (key, commence, stake, odds, status, profit, clv) VALUES (?,?,?,?,?,?,?)",
              (f"k{k}", f"2026-01-{1 + k % 28:02d}T18:00:00Z", 1.0, 2.1, "won" if w else "lost", 1.1 if w else -1.0,
               0.03 + rng.normal(0, 0.05)))
print(("PASS" if paper.stats(m)["verdict"] == "proven" else "FAIL") + "  120 στοιχήματα με θετικό CLV → «αποδείχθηκε»")
m.execute("UPDATE paper SET clv = -clv")
print(("PASS" if paper.stats(m)["verdict"] == "negative" else "FAIL") + "  αρνητικό CLV → «δεν κερδίζει»")
m.execute("DELETE FROM paper WHERE rowid > 50")
print(("PASS" if paper.stats(m)["verdict"] == "testing" else "FAIL") + "  50 στοιχήματα → «σε δοκιμή»")
m.execute(pr.DDL)
for k in range(200):
    p = 0.55 + 0.4 * rng.random()
    m.execute("INSERT INTO pred_log (pred_key, league, market, p, status) VALUES (?,?,?,?,?)",
              (f"p{k}", "E0", "1X2", p, "won" if rng.random() < p else "lost"))
cal = paper.calibration(m)
ok = (abs(cal["Είπαμε"] - cal["Βγήκε"]) < 20).all()
print(("PASS" if ok else "FAIL") + "  calibration: σωστές πιθανότητες → «Είπαμε» ≈ «Βγήκε»")
print(cal.to_string())
