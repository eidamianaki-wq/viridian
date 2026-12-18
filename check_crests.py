import storage, crests, ui_data as ud
conn = storage.connect()
data = ud.build_all(conn)
teams = sorted({(e["sport"], e[s]) for e in data["events"] for s in ("home", "away")})
crests.ensure(conn, teams)
urls = crests.all_urls(conn)
miss = [n for s, n in teams if (s, n) not in urls]
print(f"Σήματα: βρέθηκαν {len(teams) - len(miss)} από {len(teams)}")
if miss:
    print("   χωρίς σήμα (θα δείχνουν αρχικά):", ", ".join(miss))
