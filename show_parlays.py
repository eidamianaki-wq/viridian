import storage
import recommend as rc

conn = storage.connect()
cands = rc.parlay_candidates(rc.selections(conn))
print(f"Διαθέσιμες επιλογές για παρολί: {len(cands)}")
for key, title, target in rc.PROFILES:
    pl = rc.build_parlay(cands, target)
    if not pl:
        print(f"\n{title}: δεν βγαίνει")
        continue
    print(f"\n{title}: {len(pl['legs'])} επιλογές · απόδοση {pl['odds']:.2f} · πιθανότητα {pl['p']:.1%} · μέσος όρος {pl['ev']:+.1%}")
    print(pl["legs"][["league", "match", "label", "betano"]].to_string(index=False))
