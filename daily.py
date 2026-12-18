"""VIRIDIAN — ημερήσια ενημέρωση (GitHub Actions): αποδόσεις, προβλέψεις, αποτελέσματα, εξαγωγή σελίδας."""
import importlib, inspect, os, time, traceback

EXTRA = []   # (module, function, kwargs) για συλλογή αποτελεσμάτων/φύλλων αγώνα — συμπληρώνεται στο επόμενο βήμα


def step(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"OK    {name} ({time.time() - t:.0f}s)" + (f" → {str(r)[:200]}" if r is not None else ""), flush=True)
    except Exception as ex:
        print(f"ΣΦΑΛΜΑ {name}: {ex}", flush=True)
        traceback.print_exc(limit=3)


def odds():
    import recommend as rc, storage
    key = os.environ.get("ODDS_API_KEY", "")
    if not key:
        raise RuntimeError("λείπει το ODDS_API_KEY")
    params = inspect.signature(rc.refresh_all).parameters
    kw = {"days": 3} if "days" in params and params["days"].default is inspect.Parameter.empty else {}
    return rc.refresh_all(storage.connect(), key, **kw)


if __name__ == "__main__":
    for mod, fn, kw in EXTRA:
        step(f"{mod}.{fn}", lambda m=mod, f=fn, k=kw: getattr(importlib.import_module(m), f)(**k))
    if os.environ.get("SKIP_ODDS") == "yes":
        print("Χωρίς νέες αποδόσεις (μόνο ανανέωση σελίδας)")
    else:
        step("Αποδόσεις (The Odds API)", odds)
    import export
    step("Εξαγωγή σελίδας", export.main)
