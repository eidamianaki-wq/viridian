import pandas as pd
import storage
import predictions as pr

pd.set_option("display.width", 250)
conn = storage.connect()
cs = pr.cards(conn, 3)
print(f"Αγώνες με προβλέψεις: {len(cs)} (ποδόσφαιρο {sum(c['sport'] == 'football' for c in cs)}, μπάσκετ {sum(c['sport'] == 'basketball' for c in cs)})")
for c in cs[:6]:
    print(f"\n{c['match']}: " + " | ".join(f"{k}: {v}" for k, v in c["cols"].items()))
print("\nΠιο σίγουρες:")
for p in pr.top(cs)[:8]:
    print(f"  {p['label']:40s} {p['match']:45s} {p['p']:.0%}")
print("\nΚαταγράφηκαν στο ιστορικό:", pr.log(conn, cs))
