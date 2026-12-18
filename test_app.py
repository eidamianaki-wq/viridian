from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=180).run()
at.sidebar.toggle[0].set_value(True).run()
bad = 0
for p in at.sidebar.radio[0].options:
    at.sidebar.radio[0].set_value(p).run()
    if at.exception:
        bad += 1
        print(f"ΣΦΑΛΜΑ  {p}: {getattr(at.exception[0], 'value', at.exception[0])}")
    else:
        print(f"OK      {p}")
print("ΟΛΕΣ ΟΙ ΣΕΛΙΔΕΣ ΛΕΙΤΟΥΡΓΟΥΝ" if bad == 0 else f"{bad} σελίδες με σφάλμα")
