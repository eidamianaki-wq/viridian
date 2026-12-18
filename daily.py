"""VIRIDIAN — ημερήσια ενημέρωση (GitHub Actions): αποδόσεις, προβλέψεις, αποτελέσματα, εξαγωγή σελίδας."""
import importlib, os, time, traceback

EXTRA = []   # (module, function) για συλλογή αποτελεσμάτων/φύλλων αγώνα — συμπληρώνεται μετά τον έλεγχο


def step(name, fn):
    t = time.time()
    try:
        fn()
        print(f"OK    {name} ({time.time() - t:.0f}s)", flush=True)
    except Exception as ex:
        print(f"ΣΦΑΛΜΑ {name}: {ex}", flush=True)
        traceback.print_exc(limit=3)


def odds():
    import recommend as rc, storage
    f = next((getattr(rc, n) for n in ("refresh_all", "refresh", "refresh_odds") if callable(getattr(rc, n, None))), None)
    if f is None:
        raise RuntimeError("δεν βρέθηκε συνάρτηση ανανέωσης αποδόσεων")
    try:
        f(storage.connect())
    except TypeError:
        f()


if __name__ == "__main__":
    for mod, fn in EXTRA:
        step(f"{mod}.{fn}", lambda m=mod, f=fn: getattr(importlib.import_module(m), f)())
    if os.environ.get("SKIP_ODDS") == "yes":
        print("Χωρίς νέες αποδόσεις (μόνο ανανέωση σελίδας)")
    else:
        step("Αποδόσεις (The Odds API)", odds)
    import export
    step("Εξαγωγή σελίδας", export.main)
