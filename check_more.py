import collections
import storage, ui_data as ud, more_leagues as ml
conn = storage.connect()
print("Αρχείο προγράμματος football-data:", ml.fixtures_report())
data = ud.build_all(conn)
print(f"\nΑπό το αρχείο προγράμματος (με αποδόσεις): {ml.DIAG.get('from_fixtures')}")
print(f"Από πρόγραμμα The Odds API + δικό μας μοντέλο: {ml.DIAG.get('from_model')}")
for key, status, cost, left in ml.DIAG.get("calls", []):
    print(f"   {key:35s} απάντηση {status} · χρέωση {cost} credits · απομένουν {left}")
if ml.DIAG.get("stopped"):
    print("⚠️", ml.DIAG["stopped"])
for x in ml.DIAG.get("errors", [])[:10]:
    print("   σφάλμα:", x)
if ml.DIAG.get("unmatched"):
    print(f"   αγώνες που δεν ταίριαξαν ονόματα ({len(ml.DIAG['unmatched'])}):", "; ".join(ml.DIAG["unmatched"][:12]))
cnt = collections.Counter((e["comp"], ud.comp_rank(e["code"])) for e in data["events"])
print(f"\nΑγώνες επόμενων 3 ημερών: {len(data['events'])}")
for (c, rk), n in sorted(cnt.items(), key=lambda x: x[0][1]):
    print(f"   {c:35s} {n}")
ex = next((e for e in data["events"] if e["event_id"].startswith("FD-")), None)
if ex:
    print(f"\nΠαράδειγμα: {ex['match']} ({ex['comp']})")
    for t in data["info"][ex["event_id"]]["text"]:
        print("   ", t.replace("**", ""))
for stake, want, legs in ((5, 25, 4), (5, 200, 4)):
    res = ud.build_parlay(data, want / stake, legs)
    print(f"\nΠαρολί €{stake} → €{want} (μέχρι {legs} αγώνες): {len(res)} προτάσεις")
    for i, p in enumerate(res, 1):
        ok = want / stake * 0.999 <= p["odds"] <= 1.32 * want / stake and min(l["used_price"] for l in p["legs"]) >= 1.15
        print(f"  {'PASS' if ok else 'FAIL'} {i}. {len(p['legs'])} επιλογές, απόδοση {p['odds']:.2f}, πιθανότητα {p['p']:.1%}")
