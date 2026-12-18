"""VIRIDIAN — ημερήσια ενημέρωση (GitHub Actions): δεδομένα, μοντέλα, αποδόσεις, εξαγωγή σελίδας."""
import os, time, traceback


def step(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"OK    {name} ({time.time() - t:.0f}s)" + (f" → {str(r)[:160]}" if r is not None else ""), flush=True)
    except Exception as ex:
        print(f"ΣΦΑΛΜΑ {name}: {str(ex)[:300]}", flush=True)
        traceback.print_exc(limit=2)


def collect_steps():
    import config, storage, data_collector as dc
    conn, http = storage.connect(), dc.HttpClient()
    season = max(config.EL_SEASONS)
    S = [("Ποδόσφαιρο: αποτελέσματα", lambda: dc.collect_fd_main(conn, http)),
         ("Ποδόσφαιρο: έξτρα πρωταθλήματα", lambda: dc.collect_fd_extra(conn, http)),
         ("Ποδόσφαιρο: πρόγραμμα", lambda: dc.collect_fd_fixtures(conn, http))]
    for comp in config.EL_COMPETITIONS:
        S += [(f"Μπάσκετ {comp}: πρόγραμμα & αποτελέσματα", lambda c=comp: dc.collect_el_schedule(conn, http, c, season)),
              (f"Μπάσκετ {comp}: φύλλα αγώνα", lambda c=comp: dc.collect_el_boxscores(conn, c, season))]
    S += [("Έλεγχος ποιότητας δεδομένων", lambda: dc.refresh_quality(conn))]
    for comp in config.EL_COMPETITIONS:
        S += [(f"Μοντέλο μπάσκετ {comp}", lambda c=comp: __import__("basketball_models").predict_competition(conn, c)),
              (f"Μοντέλο παικτών {comp}", lambda c=comp: __import__("player_props").predict_props(conn, c))]
    S += [("Μοντέλα ποδοσφαίρου", lambda: __import__("football_models").main([]))]
    return S


def odds():
    import recommend as rc, storage
    key = os.environ.get("ODDS_API_KEY", "")
    if not key:
        raise RuntimeError("λείπει το ODDS_API_KEY")
    return rc.refresh_all(storage.connect(), key, 3)


if __name__ == "__main__":
    t0 = time.time()
    try:
        for name, fn in collect_steps():
            step(name, fn)
    except Exception as ex:
        print(f"ΣΦΑΛΜΑ συλλογή δεδομένων: {ex}", flush=True)
    if os.environ.get("SKIP_ODDS") == "yes":
        print("Χωρίς νέες αποδόσεις (δοκιμαστική εκτέλεση)")
    else:
        step("Αποδόσεις (The Odds API)", odds)
    import export
    step("Εξαγωγή σελίδας", export.main)
    print(f"Σύνολο: {(time.time() - t0) / 60:.1f} λεπτά")
