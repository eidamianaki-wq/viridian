"""BETIQ — συνδυαστικά. Τα μονά προτιμώνται.
Επιλογές από τον ΙΔΙΟ αγώνα μπλοκάρονται (συσχέτιση που δεν μοντελοποιείται).
Διαφορετικοί αγώνες θεωρούνται ανεξάρτητοι — ρητή παραδοχή που επισημαίνεται.
"""
import numpy as np

BLOCKED = ("Χωρίς πρόβλεψη", "Μόνο ανάλυση")


def build_combo(legs):
    if len(legs) < 2:
        return {"ok": False, "reason": "Χρειάζονται τουλάχιστον 2 επιλογές."}
    ids = [l["event_id"] for l in legs]
    if len(set(ids)) < len(ids):
        return {"ok": False, "reason": "Επιλογές από τον ίδιο αγώνα είναι συσχετισμένες και η συσχέτιση δεν "
                                       "μοντελοποιείται. Δεν υπολογίζεται πιθανότητα — παίξ' τες ως μονά."}
    if any(l.get("value_class") in BLOCKED or l.get("p_eff") is None or not np.isfinite(l["p_eff"]) for l in legs):
        return {"ok": False, "reason": "Κάποια επιλογή δεν έχει αξιόπιστη πιθανότητα "
                                       "(χωρίς πρόβλεψη ή μοντέλο που δεν ξεπερνά την αγορά)."}
    push = [float(l.get("push", 0.0) or 0.0) for l in legs]
    odds = float(np.prod([l["odds"] for l in legs]))
    p_all = float(np.prod([l["p_eff"] * (1 - u) for l, u in zip(legs, push)]))
    exp = float(np.prod([(1 - u) * l["p_eff"] * l["odds"] + u for l, u in zip(legs, push)]))
    cons = [l.get("p_cons") for l in legs]
    ev_cons = (float(np.prod([(1 - u) * c * l["odds"] + u for l, c, u in zip(legs, cons, push)])) - 1
               if all(c is not None and np.isfinite(c) for c in cons) else float("nan"))
    warnings = ["Τα μονά στοιχήματα προτιμώνται: η αβεβαιότητα πολλαπλασιάζεται σε κάθε σκέλος."]
    keys = [(l.get("competition"), l.get("event_date")) for l in legs]
    if len(set(keys)) < len(keys):
        warnings.append("Σκέλη από την ίδια διοργάνωση και ημέρα: πιθανή μικρή συσχέτιση που δεν μοντελοποιείται.")
    if any(l.get("value_class") not in ("Strong Value", "Potential Value") for l in legs):
        warnings.append("Περιέχει σκέλη χωρίς value: ο συνδυασμός πολλαπλασιάζει το περιθώριο του bookmaker.")
    return {"ok": True, "n_legs": len(legs), "combined_odds": odds, "p_all": p_all,
            "fair_odds": 1 / p_all if p_all > 0 else float("inf"), "ev": exp - 1, "ev_cons": ev_cons,
            "warnings": warnings}
