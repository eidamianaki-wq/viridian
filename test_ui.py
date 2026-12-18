from streamlit.testing.v1 import AppTest

def show(at, name):
    print(("OK    " if not at.exception else "ΣΦΑΛΜΑ ") + name + ("" if not at.exception else "\n" + str(at.exception)[:1500]))

at = AppTest.from_file("app.py", default_timeout=900).run()
show(at, "Σήμερα")
for k, n in (("matches", "Αγώνες"), ("slips", "Δελτία"), ("track", "Πώς τα πάμε")):
    at.button(key="nav|" + k).click().run()
    show(at, n)
at.button(key="nav|" + "matches").click().run()
at.radio(key="m_day").set_value("Όλες").run()
odd = [b for b in at.button if b.key and b.key.startswith("m|")]
seen = []
for b in odd:
    ev = b.key.split("|")[1]
    if ev not in seen:
        seen.append(ev)
        at.button(key=b.key).click().run()
    if len(seen) == 2:
        break
n = len(at.session_state["slip"])
print(("PASS" if n == 2 else "FAIL") + f"  πάτημα σε 2 αγώνες → {n} επιλογές στο δελτίο")
at.button(key="side|save").click().run()
show(at, "αποθήκευση δελτίου")
print(("PASS" if len(at.session_state["slip"]) == 0 else "FAIL") + "  το δελτίο άδειασε μετά την αποθήκευση")
at.button(key="nav|" + "slips").click().run()
dels = [b.key for b in at.button if b.key and b.key.startswith("dl|")]
print(("PASS" if dels else "FAIL") + f"  αποθηκευμένα δελτία στη σελίδα: {len(dels)}")
if dels:
    sid = dels[0].split("|")[1]
    at.button(key=dels[0]).click().run()
    at.button(key=f"dy|{sid}").click().run()
    left = [b.key for b in at.button if b.key and b.key.startswith("dl|")]
    print(("PASS" if len(left) == len(dels) - 1 else "FAIL") + "  διαγραφή με «Σίγουρα; Ναι»")
show(at, "Δελτία μετά τη διαγραφή")

navs = [b.key for b in at.button if b.key and b.key.startswith("nav|")]
print(("PASS" if len(navs) == 4 else "FAIL") + f"  κουμπιά μενού στην κορυφή: {len(navs)}  # nav-visible")
