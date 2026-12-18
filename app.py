"""BETIQ — απλή εμφάνιση: Σήμερα · Αγώνες · Δελτία · Πώς τα πάμε.  (BETIQ_UI_V2)"""
import html
import inspect
from datetime import timedelta

import pandas as pd
import streamlit as st

import crests
import paper
import predictions as pr
import recommend as rc
import slips as sl
import storage
import ui_data as ud

st.set_page_config(page_title="BETIQ", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")
D = storage.connect()
sl.init(D)
ss = st.session_state
ss.setdefault("slip", [])
ss.setdefault("edit_id", None)
ss.setdefault("edit_name", "")
WIDE = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}
VA = {"vertical_alignment": "center"} if "vertical_alignment" in inspect.signature(st.columns).parameters else {}
DIALOG = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)
WD = ["Δευ", "Τρι", "Τετ", "Πεμ", "Παρ", "Σαβ", "Κυρ"]
WD_FULL = ["Δευτέρα", "Τρίτη", "Τετάρτη", "Πέμπτη", "Παρασκευή", "Σάββατο", "Κυριακή"]

st.markdown("""<style>
footer {visibility: hidden;}
.block-container {padding-top: 3.8rem; max-width: 1150px;}
header[data-testid="stHeader"] {background: transparent;}
.tagline {color: #6b7280; font-size: 13px; margin-top: -6px;}
.brand {font-size: 26px; font-weight: 800; letter-spacing: .5px;}
.team {display: inline-flex; align-items: center; gap: 8px; font-weight: 600; line-height: 1.9;}
.muted {color: #6b7280; font-size: 13px;}
.chip {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;}
.c-green {background: #e6f4ea; color: #137333;} .c-yellow {background: #fef7e0; color: #a05a00;}
.c-orange {background: #feefe3; color: #b3470b;} .c-red {background: #fce8e6; color: #c5221f;}
.c-grey {background: #eef0f2; color: #4b5563;} .c-black {background: #374151; color: #fff;}
.pick {font-size: 21px; font-weight: 800; margin: 6px 0 2px 0;}
.leg {font-size: 13px; line-height: 1.5; margin-bottom: 4px;}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=600, show_spinner="Φορτώνω αγώνες και πιθανότητες…")
def load():
    c = storage.connect()
    data = ud.build_all(c)
    try:
        ud.log_predictions(c, data)
    except Exception:
        pass
    try:
        paper.log(c, data)
    except Exception:
        pass
    return data


@st.cache_data(ttl=3600, show_spinner="Φορτώνω τα σήματα των ομάδων…")
def crest_map(teams):
    c = storage.connect()
    try:
        crests.ensure(c, list(teams), max_new=15)
    except Exception:
        pass
    return crests.all_urls(c)


@st.cache_data(ttl=600, show_spinner=False)
def ready(updated):
    return ud.ready_slips(load())


DATA = load()
EV = {e["event_id"]: e for e in DATA["events"]}
CRESTS = crest_map(tuple(sorted({(e["sport"], e[s]) for e in DATA["events"] for s in ("home", "away")})))


# ------------------------------------------------------------ βοηθητικά
def logo(sport, name, size=22):
    url = CRESTS.get((sport, name)) or crests.initials(name)
    return f'<img src="{url}" width="{size}" height="{size}" style="object-fit:contain;vertical-align:middle">'


def team(sport, name, size=22):
    return f'<span class="team">{logo(sport, name, size)}{html.escape(name)}</span>'


def match_html(l, size=18):
    return (f'{logo(l["sport"], l["home"], size)} {html.escape(l["home"])} &nbsp;–&nbsp; '
            f'{logo(l["sport"], l["away"], size)} {html.escape(l["away"])}')


def ts(iso):
    t = pd.Timestamp(iso)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert("Europe/Athens")


def when_txt(iso):
    if iso is None or (isinstance(iso, float) and pd.isna(iso)):
        return "—"
    t = ts(iso)
    today = pd.Timestamp.now(tz="Europe/Athens").date()
    d = t.date()
    day = "Σήμερα" if d == today else "Αύριο" if d == today + timedelta(days=1) else (
        "Χθες" if d == today - timedelta(days=1) else f"{WD[t.weekday()]} {t:%d/%m}")
    return f"{day} {t:%H:%M}"


def chip(text, cls):
    return f'<span class="chip c-{cls}">{text}</span>'


def md(x):
    st.markdown(x, unsafe_allow_html=True)


def in_slip(o):
    return any(l["key"] == o["key"] for l in ss.slip)


def toggle(o):
    if in_slip(o):
        ss.slip = [l for l in ss.slip if l["key"] != o["key"]]
        return
    s = [l for l in ss.slip if not (l["event_id"] == o["event_id"] and l["market"] == o["market"] and l["line"] == o["line"])]
    s.append(dict(o))
    ss.slip = s


def remove(key):
    ss.slip = [l for l in ss.slip if l["key"] != key]


def set_slip(legs):
    ss.slip = [dict(l) for l in legs]
    ss.edit_id, ss.edit_name = None, ""
    ss.toast = "🎟️ Μπήκε στο δελτίο"


def _reset_inputs():
    for w in ("side", "page"):
        for k in ("name", "odds", "stake"):
            ss.pop(f"{w}|{k}", None)


def clear_slip():
    ss.slip, ss.edit_id, ss.edit_name = [], None, ""
    _reset_inputs()


def default_name():
    return f"Δελτίο {sl.count(D) + 1}"


def save_slip(where, as_new):
    P, _ = ud.slip_prob(D, ss.slip)
    name = (ss.get(f"{where}|name") or default_name()).strip()
    odds = ss.get(f"{where}|odds") or 0
    sl.save(D, name, ss.slip, P, float(ss.get(f"{where}|stake", 1.0)), odds if odds > 1 else None,
            None if as_new else ss.edit_id)
    ss.toast = f"💾 Αποθηκεύτηκε: {name}. Το βρίσκεις στα «Δελτία»."
    clear_slip()


def edit_slip(r):
    ss.slip, ss.edit_id, ss.edit_name = [dict(l) for l in r["legs"]], r["id"], r["name"]
    _reset_inputs()
    ss.toast = f"✏️ Το «{r['name']}» άνοιξε στο δελτίο για αλλαγές"


def del_slip(sid):
    sl.delete(D, sid)
    ss.pop("confirm_del", None)
    ss.toast = "🗑️ Διαγράφηκε"


def odd_btn(o, text, prefix):
    mark = "✓ " if in_slip(o) else ("🟢 " if o["kind"] == "go" else "🟡 " if o["kind"] == "near" else "")
    hint = (f"Πιθανότητα: {o['p']:.0%}. Αξίζει αν η Novibet δίνει {o['need']:.2f} ή παραπάνω."
            + (f" Stoiximan τώρα: {o['betano']:.2f}." if o["betano"] else ""))
    st.button(f"{mark}{text}", key=f"{prefix}|{o['key']}", on_click=toggle, args=(o,), help=hint,
              type="primary" if in_slip(o) else "secondary", **WIDE)


def row_pick(o, prefix):
    a, b = st.columns([5, 2], **VA)
    with a:
        md(f"<div class='leg'><span class='muted'>{ud.comp_name(o['code'])} · {when_txt(o['when'])}</span><br>"
           f"{match_html(o, 16)}<br><b>{html.escape(o['label'])}</b></div>")
    with b:
        odd_btn(o, f"≥ {o['need']:.2f}", prefix)


def settle_once():
    now = pd.Timestamp.now()
    if ss.get("settled_at") is None or (now - ss.settled_at).total_seconds() > 600:
        try:
            sl.settle(D)
            pr.settle(D)
            paper.settle(D)
        except Exception:
            pass
        ss.settled_at = now


# ------------------------------------------------------------ το δελτίο
def slip_panel(where):
    s = ss.slip
    md(f"### 🎟️ Το δελτίο μου {chip(str(len(s)), 'grey') if s else ''}")
    if ss.edit_id:
        st.caption(f"Αλλάζεις το αποθηκευμένο «{ss.edit_name}».")
    if not s:
        st.caption("Άδειο. Πάτα σε οποιαδήποτε επιλογή (π.χ. «1 · 2.10») για να μπει εδώ. "
                   "Μπορείς να βάλεις ποδόσφαιρο και μπάσκετ μαζί.")
        if ss.edit_id:
            st.button("Ακύρωση αλλαγών", key=f"{where}|cancel", on_click=clear_slip)
        return
    for l in s:
        a, b = st.columns([7, 1])
        with a:
            md(f"<div class='leg'>{match_html(l, 16)}<br><b>{html.escape(l['label'])}</b><br>"
               f"<span class='muted'>{ud.MN.get(l['market'], l['market'])} · {when_txt(l['when'])} · {l['p']:.0%}{' · 🔸 μοντέλο' if l.get('src') != 'αγορά' else ''}</span></div>")
        b.button("✕", key=f"{where}|rm|{l['key']}", on_click=remove, args=(l["key"],), help="Βγάλ' το από το δελτίο")
    P, approx = ud.slip_prob(D, s)
    if P <= 0:
        st.error("Αυτές οι επιλογές δεν γίνεται να βγουν όλες μαζί. Βγάλε μία.")
        st.button("🗑️ Άδειασμα", key=f"{where}|clear", on_click=clear_slip, **WIDE)
        return
    dtxt, dcls = ud.difficulty(P)
    nd = ud.need(P)
    md(f"Πιθανότητα να κερδίσει: <b>{P:.0%}</b> {chip(dtxt, dcls)}<br>"
       f"<span class='muted'>δηλαδή περίπου 1 στις {max(1, round(1 / P))} φορές</span>")
    st.markdown(f"Αξίζει μόνο αν η Novibet δίνει συνολικά **{nd:.2f}** ή παραπάνω.")
    if approx:
        st.caption("Έχεις πάνω από μία επιλογή στον ίδιο αγώνα· η πιθανότητα είναι κατά προσέγγιση.")
    stake = st.number_input("Ποσό (€)", min_value=0.5, max_value=5.0, value=1.0, step=0.5, key=f"{where}|stake",
                            help="Όριο: €5 την ημέρα.")
    odds = st.number_input("Τι απόδοση δείχνει η Novibet; (προαιρετικό)", min_value=0.0, value=0.0, step=0.05,
                           key=f"{where}|odds", help="Γράψ' την μόνο αν θέλεις να δεις αν αξίζει.")
    if odds > 1:
        if odds >= nd:
            st.success(f"🟢 Αξίζει. Αν κερδίσει παίρνεις €{stake * odds:.2f}.")
        else:
            st.warning(f"🔴 Δεν αξίζει: με {odds:.2f} χάνεις κατά μέσο όρο {abs(odds * P - 1):.0%} από ό,τι παίζεις. "
                       f"Αν κερδίσει παίρνεις €{stake * odds:.2f}.")
    else:
        st.caption(f"Με απόδοση {nd:.2f} και €{stake:g}, αν κερδίσει παίρνεις €{stake * nd:.2f}.")
    st.text_input("Όνομα δελτίου", value=ss.edit_name or default_name(), key=f"{where}|name")
    c1, c2 = st.columns(2)
    c1.button("💾 Αποθήκευση", key=f"{where}|save", type="primary", on_click=save_slip, args=(where, False), **WIDE)
    c2.button("🗑️ Άδειασμα", key=f"{where}|clear", on_click=clear_slip, **WIDE)
    if ss.edit_id:
        st.button("Αποθήκευση ως νέο δελτίο", key=f"{where}|savenew", on_click=save_slip, args=(where, True), **WIDE)


# ------------------------------------------------------------ ένας αγώνας με όλες τις επιλογές
def match_body(eid):
    e = EV[eid]
    md(team(e["sport"], e["home"], 30) + "<span class='muted'>&nbsp;&nbsp;vs&nbsp;&nbsp;</span>" + team(e["sport"], e["away"], 30))
    st.caption(f"{e['comp']} · {when_txt(e['when'])}")
    txt = DATA["info"].get(eid, {}).get("text", [])
    if txt:
        with st.container(border=True):
            st.markdown("**🔮 Η πρόβλεψή μας**  \n" + "  \n".join("• " + t for t in txt))
    os_ = DATA["opts"][eid]
    for g in dict.fromkeys(o["group"] for o in os_):
        gs = [o for o in os_ if o["group"] == g]
        md(f"<b>{g}</b> " + ("<span class='muted'>· τιμή αγοράς</span>" if all(o["src"] == "αγορά" for o in gs)
                             else "<span class='muted'>· 🔸 δικό μας μοντέλο, μη ελεγμένο</span>"))
        for i in range(0, len(gs), 2):
            cols = st.columns(2)
            for col, o in zip(cols, gs[i:i + 2]):
                with col:
                    odd_btn(o, f"{o['label']} · {o['need']:.2f}", "d")
    st.caption("Ο αριθμός = η ελάχιστη απόδοση που πρέπει να δίνει η Novibet. Goal-Goal, σκορ, κόρνερ, κάρτες και πόντοι "
               "βγαίνουν από δικά μας μοντέλα που δεν έχουν ελεγχθεί απέναντι στην αγορά — πρόσεχέ τα.")
    st.markdown(f"🎟️ Στο δελτίο: **{len(ss.slip)}** επιλογές")
    if st.button("Τέλος ✓", type="primary", key="d|done", **WIDE):
        ss.pop("open_match", None)
        st.rerun()


show_match = DIALOG("Όλες οι επιλογές του αγώνα", width="large")(match_body) if DIALOG else None


def open_match(eid):
    if show_match:
        show_match(eid)
    else:
        ss.open_match = eid
        st.rerun()


# ------------------------------------------------------------ σελίδες
def save_direct(legs, P, stake, name):
    sl.save(D, name, [dict(l) for l in legs], P, stake)
    ss.toast = f"💾 Αποθηκεύτηκε: {name}. Το βρίσκεις στα «Δελτία»."


def parlay_builder():
    st.markdown("### 🧮 Φτιάξε μου παρολί")
    st.caption("Πες μου πόσα παίζεις και πόσα θέλεις να πάρεις. Βρίσκω τους συνδυασμούς με τη μεγαλύτερη πιθανότητα να βγουν.")
    with st.form("pb_form"):
        a, b, c = st.columns(3)
        stake = a.number_input("Παίζω (€)", min_value=0.5, max_value=5.0, value=5.0, step=0.5)
        want = b.number_input("Θέλω να πάρω (€)", min_value=1.0, max_value=100000.0, value=200.0, step=5.0)
        legs = c.slider("Μέχρι πόσους αγώνες", 1, 8, 4)
        d, e = st.columns([1, 2])
        when = d.radio("Πότε", ["Σήμερα", "Αύριο", "Όλες"], index=2, horizontal=True)
        groups = e.multiselect("Τι στοιχήματα", ud.ALL_GROUPS,
                               default=["Τελικό αποτέλεσμα", "Διπλή ευκαιρία", "Γκολ", "Goal-Goal", "Νικητής", "Πόντοι"])
        est = st.checkbox("Βάλε και επιλογές χωρίς πραγματική απόδοση (Goal-Goal, σκορ, κόρνερ…) με εκτιμώμενη απόδοση")
        go = st.form_submit_button("🔎 Βρες μου παρολί", type="primary")
    if go:
        T = want / stake
        if T < 1.1:
            st.warning("Για να πάρεις αυτό το ποσό δεν χρειάζεται παρολί. Βάλε μεγαλύτερο «Θέλω να πάρω».")
            ss.pop("pb", None)
        else:
            with st.spinner("Ψάχνω συνδυασμούς…"):
                ss.pb = dict(res=ud.build_parlay(DATA, T, legs, when, groups or None, est), stake=stake, want=want, T=T)
    r = ss.get("pb")
    if not r:
        return
    st.caption(f"Για €{r['stake']:g} → €{r['want']:g} χρειάζεται συνολική απόδοση περίπου **{r['T']:.2f}**.")
    if not r["res"]:
        st.info("Δεν βρήκα συνδυασμό. Δοκίμασε περισσότερους αγώνες, «Όλες» τις μέρες ή περισσότερα είδη στοιχημάτων.")
        return
    for i, (col, p) in enumerate(zip(st.columns(len(r["res"])), r["res"])):
        with col, st.container(border=True):
            md(f"<b>Πρόταση {i + 1}</b> · απόδοση <b>{'≈' if p['est'] else ''}{p['odds']:.2f}</b>")
            for l in p["legs"]:
                md(f"<div class='leg'>{match_html(l, 16)}<br><b>{html.escape(l['label'])}</b> "
                   f"<span class='muted'>@ {l['used_price']:.2f}{' ≈' if l['est'] else ''} · {when_txt(l['when'])}</span></div>")
            dtxt, dcls = ud.difficulty(p["p"])
            md(f"Πιθανότητα <b>{p['p']:.1%}</b> {chip(dtxt, dcls)}<br><span class='muted'>1 στις {max(1, round(1 / p['p']))} φορές · "
               f"€{r['stake']:g} → €{r['stake'] * p['odds']:.2f}</span>")
            st.caption(f"Κατά μέσο όρο {'χάνει' if p['ev'] < 0 else 'κερδίζει'} {abs(p['ev']):.0%} από ό,τι παίζεις.")
            st.button("➕ Στο δελτίο", key=f"pb|add|{i}", on_click=set_slip, args=(p["legs"],), **WIDE)
            st.button("💾 Αποθήκευση", key=f"pb|save|{i}", on_click=save_direct,
                      args=(p["legs"], p["p"], r["stake"], f"Παρολί €{r['stake']:g} → €{r['want']:g} ({i + 1})"), **WIDE)
    st.caption("Οι αποδόσεις είναι της Stoiximan ή, όπου δεν υπάρχει, ο μέσος όρος των εταιρειών. «≈» = εκτίμηση "
               "(σωστή απόδοση μείον ~6% που κρατούν οι εταιρείες). Στη Novibet μπορεί να διαφέρουν λίγο. "
               "Τα παρολί κατά μέσο όρο χάνουν — όσο περισσότεροι αγώνες, τόσο περισσότερο.")


def page_home():
    now = pd.Timestamp.now(tz="Europe/Athens")
    st.markdown(f"## Σήμερα · {WD_FULL[now.weekday()]} {now:%d/%m}")
    go, near = ud.opportunities(DATA), ud.near_list(DATA)
    settle_once()
    ps = paper.stats(D)
    if ps["verdict"] == "proven":
        st.success(f"✅ Το σύστημα αποδείχθηκε σε {ps['n']} εικονικά στοιχήματα: νικά σταθερά την τελική απόδοση.")
    elif ps["verdict"] == "negative":
        st.error(f"❌ Σε {ps['n']} εικονικά στοιχήματα το σύστημα ΔΕΝ κερδίζει. Μην παίζεις αληθινά χρήματα με βάση αυτό.")
    else:
        st.info(f"🧪 Το σύστημα είναι σε δοκιμή: {ps['n']} από {paper.N_PROOF} εικονικά στοιχήματα. "
                "Μέχρι να αποδειχθεί, παίζε μικρά ποσά ή καθόλου. Δες «📊 Πώς τα πάμε».")
    today = [e for e in DATA["events"] if ts(e["when"]).date() == now.date()]
    open_n = sum(1 for r in sl.rows(D) if r["status"] in ("open", "check"))
    c = st.columns(3)
    c[0].metric("Αγώνες σήμερα", len(today))
    c[1].metric("Στοιχήματα που αξίζουν", len(go))
    c[2].metric("Ανοιχτά δελτία μου", open_n)
    a, b = st.columns([3, 1], **VA)
    a.caption(f"Αποδόσεις ενημερώθηκαν: {when_txt(DATA['updated'])}")
    ref = next((getattr(rc, n) for n in ("refresh_all", "refresh", "refresh_odds") if callable(getattr(rc, n, None))), None)
    if ref and b.button("🔄 Ανανέωση", help="Φέρνει τις τελευταίες αποδόσεις (περίπου 12 από τα 500 δωρεάν credits του μήνα)", **WIDE):
        with st.spinner("Φέρνω αποδόσεις…"):
            try:
                try:
                    ref(D)
                except TypeError:
                    ref()
                load.clear()
                st.rerun()
            except Exception as ex:
                st.error(f"Δεν έγινε ανανέωση: {ex}")

    st.markdown("### 🎯 Η πρόταση της ημέρας")
    if go:
        o = go[0]
        with st.container(border=True):
            md(f"<span class='muted'>{ud.comp_name(o['code'])} · {when_txt(o['when'])}</span><br>{match_html(o, 24)}")
            md(f"<div class='pick'>{html.escape(o['label'])}</div>")
            m = st.columns(3)
            m[0].metric("Παίξ' το αν η Novibet δίνει", f"≥ {o['need']:.2f}")
            m[1].metric("Stoiximan τώρα", f"{o['betano']:.2f}")
            m[2].metric("Πόσα να βάλεις", f"€{ud.stake(o):g}")
            st.caption(f"Πιθανότητα να βγει: {o['p']:.0%}. Η Stoiximan πληρώνει παραπάνω από τη «σωστή» απόδοση — γι' αυτό "
                       "αξίζει. Δεν σημαίνει ότι σίγουρα θα κερδίσει.")
            odd_btn(o, "Στο δελτίο" if in_slip(o) else "➕ Βάλ' το στο δελτίο", "h")
        if len(go) > 1:
            with st.expander(f"Άλλα {len(go) - 1} που αξίζουν"):
                for x in go[1:8]:
                    row_pick(x, "h2")
    else:
        with st.container(border=True):
            st.markdown("#### 😌 Σήμερα δεν αξίζει κανένα στοίχημα")
            st.write("Συγκρίναμε κάθε απόδοση με τη «σωστή» και καμία δεν πληρώνει αρκετά. Είναι το πιο συνηθισμένο: "
                     "οι εταιρείες κρατούν 4–6% σε κάθε στοίχημα. Το καλύτερο σήμερα είναι να μην παίξεις — ή να "
                     "παίξεις λίγα, για διασκέδαση.")
        if near:
            st.markdown("**Έφτασαν πολύ κοντά** — αξίζουν μόνο αν η Novibet δίνει τον αριθμό δεξιά:")
            for x in near[:3]:
                row_pick(x, "hn")

    parlay_builder()

    st.markdown("### 🎟️ Έτοιμα δελτία")
    st.caption("Από τις πιο πιθανές επιλογές, για τρεις στόχους. Όλα τα παρολί κατά μέσο όρο χάνουν λίγο — "
               "παίξ' τα μόνο για διασκέδαση.")
    rs = ready(str(DATA["updated"]))
    if not rs:
        st.caption("Δεν υπάρχουν αρκετοί αγώνες με αποδόσεις για έτοιμα δελτία.")
    for col, r in zip(st.columns(max(1, len(rs))), rs):
        with col, st.container(border=True):
            md(f"<b>{r['name']}</b><br><span class='muted'>Απόδοση Stoiximan</span> <b>{r['odds']:.2f}</b>")
            for l in r["legs"]:
                md(f"<div class='leg'>{match_html(l, 16)}<br><b>{html.escape(l['label'])}</b> "
                   f"<span class='muted'>· {when_txt(l['when'])}</span></div>")
            dtxt, dcls = ud.difficulty(r["p"])
            md(f"Πιθανότητα <b>{r['p']:.0%}</b> {chip(dtxt, dcls)}<br>"
               f"<span class='muted'>Με €5 → €{5 * r['odds']:.0f} αν κερδίσει</span>")
            st.button("➕ Στο δελτίο", key=f"rs|{r['target']}", on_click=set_slip, args=(r["legs"],), **WIDE)

    with st.expander("❓ Πώς δουλεύει (διάβασέ το μία φορά)"):
        st.markdown(
            "1. Για κάθε επιλογή υπολογίζουμε **πόσο πιθανή** είναι — κυρίως από την Pinnacle, την εταιρεία με τις πιο "
            "ακριβείς αποδόσεις.\n"
            "2. Από την πιθανότητα βγαίνει η **«σωστή» απόδοση**. Ο αριθμός σε κάθε κουμπί είναι η σωστή απόδοση + 2%.\n"
            "3. Αν η Novibet δίνει **αυτόν τον αριθμό ή παραπάνω → αξίζει**. Αν δίνει λιγότερο → μακροπρόθεσμα χάνεις.\n"
            "4. Πάτα κουμπιά για να φτιάξεις **δελτίο**, αποθήκευσέ το, και άνοιξέ το από τα «🎟️ Δελτία» όταν πας στη Novibet.\n"
            "5. Μετά τους αγώνες το BETIQ ελέγχει **μόνο του** αν κέρδισε.\n\n"
            "Όριο €5 την ημέρα. Κανένα μοντέλο δεν εγγυάται κέρδος.")


def page_matches():
    st.markdown("## ⚽🏀 Αγώνες")
    if not show_match and ss.get("open_match") in EV:
        with st.container(border=True):
            match_body(ss.open_match)
    st.caption("Σε κάθε κουμπί βλέπεις την **ελάχιστη απόδοση** που πρέπει να δίνει η Novibet για να αξίζει. "
               "🟢 = η Stoiximan ήδη δίνει αρκετά · 🟡 = πολύ κοντά. Πάτα για να μπει στο δελτίο, ξαναπάτα για να βγει.")
    f1, f2 = st.columns([1, 1.4])
    day = f1.radio("Πότε", ["Σήμερα", "Αύριο", "Όλες"], horizontal=True, key="m_day")
    today = pd.Timestamp.now(tz="Europe/Athens").date()
    evs = DATA["events"]
    if day != "Όλες":
        want = today if day == "Σήμερα" else today + timedelta(days=1)
        evs = [e for e in evs if ts(e["when"]).date() == want]
    comps = list(dict.fromkeys(e["comp"] for e in evs))
    comp = f2.selectbox("Διοργάνωση", ["Όλες"] + comps, key="m_comp")
    if comp != "Όλες":
        evs = [e for e in evs if e["comp"] == comp]
    if not evs:
        st.info("Δεν υπάρχουν αγώνες γι' αυτή την επιλογή.")
        return
    sym = {"H": "1", "D": "X", "A": "2"}
    cur = None
    for e in evs:
        if e["comp"] != cur:
            cur = e["comp"]
            st.markdown(f"#### {cur}")
        main = [o for o in DATA["opts"][e["event_id"]] if o["market"] in ("1X2", "ML")]
        with st.container(border=True):
            c = st.columns([1.15, 3.7, 1.25, 1.25, 1.25, 1.1], **VA)
            c[0].markdown(f"<span class='muted'>{when_txt(e['when'])}</span>", unsafe_allow_html=True)
            c[1].markdown(team(e["sport"], e["home"]) + "<br>" + team(e["sport"], e["away"]), unsafe_allow_html=True)
            slots = {"H": c[2], "D": c[3], "A": c[4]}
            for o in main:
                with slots[o["sel"]]:
                    odd_btn(o, f"{sym[o['sel']]} · {o['need']:.2f}", "m")
            if e["sport"] == "basketball":
                c[3].markdown("<div class='muted' style='text-align:center'>—</div>", unsafe_allow_html=True)
            with c[5]:
                if st.button("Όλα ›", key=f"more|{e['event_id']}", help="Γκολ, Goal-Goal, σκορ, κόρνερ, κάρτες, πόντοι…", **WIDE):
                    open_match(e["event_id"])


STATUS = {"open": ("⏳ Ανοιχτό", "grey"), "check": ("❔ Θέλει έλεγχο", "yellow"),
          "won": ("✅ Κέρδισε", "green"), "lost": ("❌ Έχασε", "red")}


def saved_card(r):
    sid, res = r["id"], r["result"] or {}
    with st.container(border=True):
        t, cls = STATUS.get(r["status"], STATUS["open"])
        md(f"<b>{html.escape(r['name'])}</b> {chip(t, cls)} " + (chip("🎯 Το έπαιξα", "black") if r["played"] else "")
           + f"<br><span class='muted'>Αποθηκεύτηκε {when_txt(r['created_at'])}</span>")
        icon = {True: "✅", False: "❌", "manual": "❔"}
        for l in r["legs"]:
            md(f"<div class='leg'>{icon.get(res.get(l['key']), '⏳')} {match_html(l, 16)} "
               f"<span class='muted'>· {when_txt(l['when'])}</span><br>&nbsp;&nbsp;&nbsp;&nbsp;<b>{html.escape(l['label'])}</b> "
               f"<span class='muted'>({ud.MN.get(l['market'], '')})</span></div>")
        P = r.get("prob") or 0
        line = (f"Πιθανότητα **{P:.0%}** · ελάχιστη απόδοση Novibet **{r['need']:.2f}** · ποσό **€{r['stake']:g}**"
                if P > 0 and r.get("need") else f"Ποσό **€{r['stake']:g}**")
        if r.get("odds") and r["odds"] == r["odds"]:
            line += f" · απόδοση **{r['odds']:.2f}**"
        st.markdown(line)
        with st.expander("📋 Αντιγραφή για τη Novibet"):
            st.code(sl.as_text(r), language=None)
        b = st.columns(4)
        b[0].button("✏️ Αλλαγές", key=f"ed|{sid}", on_click=edit_slip, args=(r,), **WIDE)
        b[1].button("↩️ Δεν το έπαιξα" if r["played"] else "🎯 Το έπαιξα", key=f"pl|{sid}", on_click=sl.set_played,
                    args=(D, sid, 0 if r["played"] else 1), **WIDE)
        if ss.get("confirm_del") == sid:
            b[2].button("Σίγουρα; Ναι", key=f"dy|{sid}", type="primary", on_click=del_slip, args=(sid,), **WIDE)
            b[3].button("Όχι", key=f"dn|{sid}", on_click=ss.pop, args=("confirm_del", None), **WIDE)
        else:
            b[2].button("🗑️ Διαγραφή", key=f"dl|{sid}", on_click=ss.__setitem__, args=("confirm_del", sid), **WIDE)
        if r["status"] == "check":
            st.caption("Δεν βρήκα στοιχεία για κάποια επιλογή (π.χ. κόρνερ). Πες μου εσύ:")
            x, y = st.columns(2)
            x.button("✅ Κέρδισε", key=f"sw|{sid}", on_click=sl.set_status, args=(D, sid, "won"), **WIDE)
            y.button("❌ Έχασε", key=f"sx|{sid}", on_click=sl.set_status, args=(D, sid, "lost"), **WIDE)


def page_slips():
    st.markdown("## 🎟️ Δελτία")
    left, right = st.columns([1, 1.3], gap="large")
    with left, st.container(border=True):
        slip_panel("page")
    with right:
        st.markdown("### 💾 Αποθηκευμένα")
        settle_once()
        rows = sl.rows(D)
        flt = st.radio("Δείξε", ["Ανοιχτά", "Τελειωμένα", "Όλα"], horizontal=True, key="s_flt", label_visibility="collapsed")
        if flt == "Ανοιχτά":
            rows = [r for r in rows if r["status"] in ("open", "check")]
        elif flt == "Τελειωμένα":
            rows = [r for r in rows if r["status"] in ("won", "lost")]
        if not rows:
            st.caption("Τίποτα εδώ ακόμα. Φτιάξε ένα δελτίο και πάτα «💾 Αποθήκευση».")
        for r in rows:
            saved_card(r)


def page_track():
    st.markdown("## 📊 Πώς τα πάμε")
    settle_once()
    s = paper.stats(D)
    st.markdown("### 🧪 Εικονικό ταμείο")
    st.caption(f"Κάθε «στοίχημα που αξίζει» παίζεται αυτόματα εδώ με ψεύτικα χρήματα (αρχή €{paper.START:.0f}), "
               "με την απόδοση της Stoiximan και το ποσό που προτείνει η εφαρμογή. Έτσι βλέπουμε αν το σύστημα "
               "κερδίζει, πριν μπουν αληθινά χρήματα.")
    if s["verdict"] == "proven":
        st.success(f"✅ Αποδείχθηκε: σε {s['n']} στοιχήματα νικάμε σταθερά την τελική απόδοση.")
    elif s["verdict"] == "negative":
        st.error(f"❌ Σε {s['n']} στοιχήματα το σύστημα χάνει από την τελική απόδοση. Δεν έχει πλεονέκτημα.")
    else:
        st.info(f"🧪 Σε δοκιμή: {s['n']} από {paper.N_PROOF} στοιχήματα. Η ετυμηγορία βγαίνει όταν φτάσουμε τα "
                f"{paper.N_PROOF} — όχι νωρίτερα, γιατί με λίγα στοιχήματα η τύχη μετράει περισσότερο από την αξία.")
    c = st.columns(4)
    c[0].metric("Υπόλοιπο", f"€{s['balance']:.2f}", f"{s['profit']:+.2f}" if s["n"] else None)
    c[1].metric("Στοιχήματα", f"{s['n']} κλειστά", f"{s['open']} ανοιχτά", delta_color="off")
    c[2].metric("Κέρδος ανά €100", f"€{s['roi'] * 100:+.1f}" if s["roi"] is not None else "—",
                help="Πόσα κερδίζουμε (ή χάνουμε) για κάθε €100 που παίζονται. Αλλιώς: ROI.")
    c[3].metric("Νίκη επί της τελικής απόδοσης", f"{s['clv']:+.1%}" if s["clv"] is not None else "—",
                help="Πόσο καλύτερη ήταν η απόδοση που πήραμε από τη «σωστή» λίγο πριν τον αγώνα (Pinnacle). "
                     "Αν είναι σταθερά θετικό, το σύστημα έχει πραγματικό πλεονέκτημα — ακόμα κι αν χάνουμε μερικά. "
                     "Αλλιώς: CLV.")
    if s["n"]:
        st.line_chart(s["curve"])
    if s["clv_n"] < s["n"]:
        st.caption("Η «νίκη επί της τελικής απόδοσης» μετριέται μόνο όταν υπάρχει νεότερη τιμή Pinnacle μετά την πρόταση. "
                   "Με μία ανανέωση την ημέρα, κάποια στοιχήματα δεν έχουν.")
    if not s["rows"].empty:
        with st.expander("Όλα τα εικονικά στοιχήματα"):
            r = s["rows"]
            st.dataframe(pd.DataFrame({
                "Αγώνας": r["match"], "Επιλογή": r["label"], "Πότε": r["commence"].map(when_txt),
                "Απόδοση": r["odds"].round(2), "Ποσό (€)": r["stake"],
                "Αποτέλεσμα": r["status"].map({"open": "⏳", "won": "✅", "lost": "❌"}),
                "Κέρδος (€)": r["profit"].round(2)}), hide_index=True)

    st.markdown("### 🎯 Πόσο σωστές είναι οι πιθανότητές μας")
    st.caption("Όταν λέμε «70%», βγαίνει πράγματι περίπου 7 στις 10; Αν «Είπαμε» και «Βγήκε» είναι κοντά, οι πιθανότητες "
               "είναι σωστές. Χρειάζονται αρκετές δεκάδες προβλέψεις σε κάθε γραμμή για να βγει συμπέρασμα.")
    cal = paper.calibration(D)
    if cal.empty:
        st.caption("Δεν υπάρχουν ακόμα αποτελέσματα. Οι προβλέψεις καταγράφονται μόνες τους και ελέγχονται μετά τον αγώνα.")
    else:
        a, b = st.columns([1, 1.3])
        a.dataframe(cal.rename(columns={"Είπαμε": "Είπαμε (%)", "Βγήκε": "Βγήκε (%)"}))
        try:
            b.bar_chart(cal[["Είπαμε", "Βγήκε"]], stack=False)
        except TypeError:
            b.line_chart(cal[["Είπαμε", "Βγήκε"]])
        x, y = st.columns(2)
        with x:
            st.markdown("**Ανά διοργάνωση**")
            st.dataframe(paper.breakdown(D, "league"))
        with y:
            st.markdown("**Ανά είδος στοιχήματος**")
            st.dataframe(paper.breakdown(D, "market"))
    st.caption("Πολλές επιτυχίες ΔΕΝ σημαίνουν κέρδος: ένα 85% πληρώνει συνήθως κάτω από 1.18.")

    st.markdown("### 🎟️ Τα δελτία μου")
    rows = sl.rows(D)
    won = [r for r in rows if r["status"] == "won"]
    lost = [r for r in rows if r["status"] == "lost"]
    played = [r for r in won + lost if r["played"]]
    with_odds = [r for r in played if r.get("odds") and r["odds"] == r["odds"]]
    pnl = sum(r["stake"] * (r["odds"] - 1) if r["status"] == "won" else -r["stake"] for r in with_odds)
    c = st.columns(4)
    c[0].metric("Αποθηκευμένα", len(rows))
    c[1].metric("Κέρδισαν", len(won))
    c[2].metric("Έχασαν", len(lost))
    c[3].metric("Κέρδος/ζημιά (όσα έπαιξα)", f"€{pnl:+.2f}" if with_odds else "—")
    if len(with_odds) < len(played):
        st.caption("Για όσα έπαιξες χωρίς να γράψεις απόδοση, δεν μπορώ να υπολογίσω ποσά.")


# ------------------------------------------------------------ μενού
NAV = {"home": "🏠 Σήμερα", "matches": "⚽🏀 Αγώνες", "slips": "🎟️ Δελτία", "track": "📊 Πώς τα πάμε"}
if "toast" in ss:
    st.toast(ss.pop("toast"))
ss.setdefault("nav", "home")


def go_to(k):
    ss.nav = k


top = st.columns([1.35, 1, 1, 1, 1.15], **VA)
with top[0]:
    md('<div class="brand">🎯 BETIQ</div><div class="tagline">Σου λέει πότε ένα στοίχημα αξίζει</div>')
for col, (k, label) in zip(top[1:], NAV.items()):
    col.button(label + (f" ({len(ss.slip)})" if k == "slips" and ss.slip else ""), key=f"nav|{k}", on_click=go_to,
               args=(k,), type="primary" if ss.nav == k else "secondary", **WIDE)
st.divider()
nav = ss.nav
with st.sidebar:
    if nav != "slips":
        slip_panel("side")
    else:
        st.caption("Το δελτίο είναι στη σελίδα.")
if nav != "slips" and ss.slip:
    st.caption(f"🎟️ Στο δελτίο: {len(ss.slip)} επιλογές — το βλέπεις αριστερά (στο κινητό: ☰) ή στα «Δελτία».")
{"home": page_home, "matches": page_matches, "slips": page_slips, "track": page_track}[nav]()
