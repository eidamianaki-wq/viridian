"""BETIQ — εφαρμογή. Στατιστική πληροφόρηση, όχι υπόσχεση κέρδους. Δεν τοποθετεί στοιχήματα."""
from __future__ import annotations

import json
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

import bankroll as bk
import combination_engine as ce
import config
import football_models as fm
import odds_api as oa
import player_props as pp
import storage
import value_engine as ve

st.set_page_config(page_title="BETIQ", page_icon="📊", layout="wide")
try:
    for _k in ("BETIQ_DATA_URL", "ODDS_API_KEY"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k]).strip()
except Exception:
    pass


@st.cache_resource(ttl=3600, show_spinner="Φόρτωση δεδομένων…")
def _db_status():
    return storage.ensure_local_db()


DB_STATUS = _db_status()
D = storage.connect()
with D:
    D.executescript(oa.DDL)
U = ve.connect_user()
try:
    bk.settle_open(U, D)
    bk.update_clv(U, D)
except Exception as _e:
    st.sidebar.warning(f"Εκκαθάριση: {type(_e).__name__}")

SPORTS = {"Ποδόσφαιρο": "football", "Μπάσκετ": "basketball", "Player props": "props"}
MARKET_LABEL = {"1X2": "1Χ2", "DC": "Διπλή ευκαιρία", "DNB": "Draw No Bet", "OU": "Over/Under γκολ",
                "BTTS": "Goal-Goal", "TEAM_H": "Γκολ γηπεδούχου", "TEAM_A": "Γκολ φιλοξενούμενου",
                "AH": "Asian Handicap", "HT_1X2": "Ημίχρονο 1Χ2", "HT_OU": "Over/Under ημιχρόνου",
                "CS": "Ακριβές σκορ", "ML": "Νικητής (με παράταση)", "HCP": "Handicap πόντων",
                "TOT": "Σύνολο πόντων", "TT_H": "Πόντοι γηπεδούχου", "TT_A": "Πόντοι φιλοξενούμενου",
                "PTS": "Πόντοι", "REB": "Ριμπάουντ", "AST": "Ασίστ", "PR": "Πόντοι+Ριμπ.", "PA": "Πόντοι+Ασίστ",
                "RA": "Ριμπ.+Ασίστ", "PRA": "Π+Ρ+Α", "3PM": "Τρίποντα", "STL": "Κλεψίματα", "BLK": "Κοψίματα"}
SEL_LABEL = {"H": "1 (γηπεδούχος)", "D": "Χ", "A": "2 (φιλοξενούμενος)", "O": "Over", "U": "Under",
             "Y": "Ναι", "N": "Όχι", "1X": "1Χ", "12": "12", "X2": "Χ2"}
SEL_ORDER = {"H": 0, "D": 1, "A": 2, "O": 0, "U": 1, "Y": 0, "N": 1, "1X": 0, "12": 1, "X2": 2}
NO_LINE = {"1X2", "DC", "DNB", "BTTS", "HT_1X2", "CS", "ML"}
SOURCE_LABEL = {"market_ref_pinnacle": "Pinnacle (δίκαιη τιμή)", "dixon_coles_v1": "Dixon-Coles", "elo_v1": "Elo",
                "bb_ratings_v1": "Μοντέλο μπάσκετ", "props_nb_v2": "Μοντέλο props"}
VALUE = ("Strong Value", "Potential Value")
VALUE_LABEL = {"Strong Value": "💎 Ισχυρή ευκαιρία", "Potential Value": "🟡 Πιθανή ευκαιρία", "No Value": "Χωρίς ευκαιρία",
               "Negative Value": "Πληρώνει λιγότερο απ' όσο αξίζει", "Μόνο ανάλυση": "Μόνο για ανάλυση",
               "Χωρίς πρόβλεψη": "Χωρίς πρόβλεψη"}
PLAIN = {
    "Ημ/νία": "Ημερομηνία", "Διοργ.": "Διοργάνωση", "Προβλ. σκορ": "Προβλεπόμενο σκορ",
    "P(1)": "Πιθανότητα νίκης γηπεδούχου", "Διάστημα P(1)": "Εύρος αβεβαιότητας της πιθανότητας",
    "Fair 1": "Σωστή απόδοση 1 (γηπεδούχος)", "Fair Χ": "Σωστή απόδοση Χ (ισοπαλία)", "Fair 2": "Σωστή απόδοση 2 (φιλοξενούμενος)",
    "Handicap 1": "Handicap γηπεδούχου (γραμμή @ σωστή απόδοση)", "Confidence": "Βεβαιότητα",
    "Pinnacle 1/X/2": "Αποδόσεις Pinnacle (1 / Χ / 2)", "Γραμμή O/U": "Γραμμή γκολ (Πάνω / Κάτω)",
    "Fair Over": "Σωστή απόδοση «Πάνω»", "Fair Under": "Σωστή απόδοση «Κάτω»", "Τιμή από": "Ενημέρωση τιμής",
    "Fair": "Σωστή απόδοση", "EV": "Αναμενόμενο κέρδος ανά €1", "EV συντηρ.": "Αναμενόμενο κέρδος ανά €1 (συντηρητικά)",
    "Πηγή": "Από πού βγαίνει η πιθανότητα", "Κατάσταση πηγής": "Έχει αποδειχθεί αυτή η πηγή;",
    "Γκανιότα": "Προμήθεια bookmaker", "Ποιότητα": "Ποιότητα δεδομένων", "Βιβλίο": "Bookmaker",
    "#": "Θέση", "Αγ": "Αγώνες", "Ν": "Νίκες", "Ι": "Ισοπαλίες", "Η": "Ήττες", "ΓΥ": "Γκολ υπέρ", "ΓΚ": "Γκολ κατά",
    "Β": "Βαθμοί", "Δ": "Διαφορά γκολ", "Β/αγ εντός": "Βαθμοί ανά αγώνα εντός έδρας", "Β/αγ εκτός": "Βαθμοί ανά αγώνα εκτός έδρας",
    "match_date": "Ημερομηνία", "home_team": "Γηπεδούχος", "away_team": "Φιλοξενούμενος", "home_goals": "Γκολ γηπεδούχου",
    "away_goals": "Γκολ φιλοξενούμενου", "ht_home_goals": "Γκολ γηπεδούχου στο ημίχρονο",
    "ht_away_goals": "Γκολ φιλοξενούμενου στο ημίχρονο", "home_shots": "Σουτ γηπεδούχου", "away_shots": "Σουτ φιλοξενούμενου",
    "home_corners": "Κόρνερ γηπεδούχου", "away_corners": "Κόρνερ φιλοξενούμενου", "qc_flags": "Σημειώσεις ελέγχου",
    "Pace": "Κατοχές ανά αγώνα (ρυθμός)", "ORtg": "Πόντοι που βάζει ανά 100 κατοχές",
    "DRtg": "Πόντοι που δέχεται ανά 100 κατοχές", "Net": "Διαφορά (βάζει − δέχεται)",
    "Λεπτά (προβλ.)": "Προβλεπόμενα λεπτά", "Πόντοι (προβλ.)": "Προβλεπόμενοι πόντοι", "ΜΟ": "Μέσος όρος σεζόν",
    "ΜΟ σεζόν": "Μέσος όρος σεζόν", "Τελ. 5": "Μέσος όρος τελευταίων 5 αγώνων", "Τελ. 10": "Μέσος όρος τελευταίων 10 αγώνων",
    "Τυπ. απόκλιση": "Πόσο κυμαίνεται (τυπική απόκλιση)", "CV (σταθερότητα)": "Αστάθεια (μικρό = σταθερός παίκτης)",
    "bet_id": "Α/Α", "created_at": "Καταχωρήθηκε", "event_label": "Αγώνας", "market": "Αγορά", "selection": "Επιλογή",
    "line": "Γραμμή", "odds": "Απόδοση", "stake": "Ποσό (€)", "status": "Κατάσταση", "return_amount": "Επιστροφή (€)",
    "clv": "Πόσο καλύτερη η τιμή από την τελική", "value_class": "Κατηγορία", "bookmaker": "Bookmaker",
    "στοιχήματα": "Στοιχήματα", "ποντάρισμα": "Ποντάρισμα (€)", "P_L": "Κέρδος ή ζημιά (€)",
    "μέσο_CLV": "Πόσο καλύτερες οι τιμές από τις τελικές", "yield": "Κέρδος ανά €1 που παίχτηκε",
    "id": "Κωδικός", "name": "Όνομα", "sport": "Άθλημα", "access": "Πρόσβαση", "reliability": "Αξιοπιστία",
    "provides": "Τι δεδομένα δίνει", "notes": "Σημειώσεις", "run_id": "Α/Α", "source_id": "Πηγή δεδομένων",
    "scope": "Τι ενημερώθηκε", "started_at": "Ώρα", "rows_written": "Γραμμές", "message": "Μήνυμα",
    "% Έγκυρα": "% έγκυρων αγώνων", "% Ημίχρονο": "% αγώνων με σκορ ημιχρόνου", "% Σουτ": "% αγώνων με σουτ",
    "% Σουτ εστίας": "% αγώνων με σουτ στην εστία", "% Κόρνερ": "% αγώνων με κόρνερ", "% Κάρτες": "% αγώνων με κάρτες",
    "% Φάουλ": "% αγώνων με φάουλ", "% Closing odds": "% αγώνων με τελικές αποδόσεις",
    "Ελάχ. αγώνες/ομάδα": "Λιγότεροι αγώνες κάποιας ομάδας", "QC σημάνσεις": "Αγώνες με προβληματικά στοιχεία",
    "% με box score": "% αγώνων με στατιστικά παικτών", "Αποκλίσεις σκορ": "Ασυμφωνίες σκορ", "Βαθμός": "Βαθμός ποιότητας",
    "ROI / Yield": "Κέρδος ως % ταμείου / ανά €1 που παίχτηκε", "Μέσο CLV": "Πόσο καλύτερες οι τιμές από τις τελικές",
    "Μέγιστο drawdown": "Μεγαλύτερη πτώση ταμείου", "Fair απόδοση": "Σωστή απόδοση", "EV συντηρητικό": "Αναμενόμενο κέρδος (συντηρητικά)",
    "Dixon-Coles 1/Χ/2": "Πιθανότητες μοντέλου (1 / Χ / 2)", "Pinnacle 1/Χ/2": "Πιθανότητες αγοράς (1 / Χ / 2)",
    "Over 2.5 / Goal-Goal": "Πάνω από 2.5 γκολ / Σκοράρουν και οι δύο", "P(Over) / P(Under)": "Πιθανότητα «Πάνω» / «Κάτω»",
    "Credits The Odds API": "Δωρεάν μονάδες αποδόσεων που απομένουν",
    "Credits The Odds API (μήνας)": "Δωρεάν μονάδες αποδόσεων που απομένουν (μήνας)",
    "Bankroll (πραγματικό)": "Ταμείο (πραγματικά χρήματα)", "Bankroll": "Ταμείο",
    "Επιλογές με πιθανό value": "Επιλογές με πιθανή ευκαιρία",
}
from streamlit.delta_generator import DeltaGenerator as _DG


def _plainify(data):
    if isinstance(data, pd.DataFrame):
        data = data.rename(columns=lambda c: PLAIN.get(c, c))
        if data.index.name in PLAIN:
            data = data.rename_axis(PLAIN[data.index.name])
    return data


if not getattr(_DG, "_betiq_plain", False):
    _df0, _m0 = _DG.dataframe, _DG.metric
    _DG.dataframe = lambda self, data=None, *a, **k: _df0(self, _plainify(data), *a, **k)
    _DG.metric = lambda self, label, *a, **k: _m0(self, PLAIN.get(label, label), *a, **k)
    _DG._betiq_plain = True
if not hasattr(st, "_betiq_df0"):
    st._betiq_df0, st._betiq_m0 = st.dataframe, st.metric
st.dataframe = lambda data=None, *a, **k: st._betiq_df0(_plainify(data), *a, **k)
st.metric = lambda label, *a, **k: st._betiq_m0(PLAIN.get(label, label), *a, **k)


def q(sql, params=()):
    return ve._q(D, sql, params)


def nn(x):
    if x is None:
        return None
    try:
        return None if pd.isna(x) else x
    except (TypeError, ValueError):
        return x


def pct(x, signed=False):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(x):
        return "—"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def ofmt(x):
    try:
        x = float(x)
        return f"{x:.2f}" if np.isfinite(x) else "—"
    except (TypeError, ValueError):
        return "—"


GR_DAYS = ["Δευ", "Τρι", "Τετ", "Πεμ", "Παρ", "Σαβ", "Κυρ"]


def athens(ts):
    x = pd.to_datetime(ts, utc=True).tz_convert("Europe/Athens")
    return f"{GR_DAYS[x.weekday()]} {x.strftime('%d/%m %H:%M')}"


def sel_label(m, s, player=None):
    if m in ve.PROP_STATS:
        return f"{player or ''} {'Over' if s == 'O' else 'Under'}".strip()
    return s if m == "CS" else SEL_LABEL.get(s, s)


def football_events(days=7):
    b = oa.board(D)
    cols = ["event_id", "label", "date", "competition", "tot_line"]
    if b.empty:
        return pd.DataFrame(columns=cols)
    end = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    b = b[b["commence_time"] <= end]
    return pd.DataFrame({
        "event_id": b["event_id"],
        "label": [f"{athens(t)} · {c} · {h} - {a}" for t, c, h, a in
                  zip(b["commence_time"], b["fd_code"], b["home_team"], b["away_team"])],
        "date": pd.to_datetime(b["commence_time"], utc=True).dt.tz_convert("Europe/Athens").dt.strftime("%Y-%m-%d"),
        "competition": b["fd_code"], "tot_line": b["tot_line"]}).reset_index(drop=True)


def basket_events(days=10):
    t, e = date.today().isoformat(), (date.today() + timedelta(days=days)).isoformat()
    g = q("SELECT game_id AS event_id, game_date AS date, competition, home_team, away_team FROM basket_games "
          "WHERE played=0 AND game_date BETWEEN ? AND ? ORDER BY game_date", (t, e))
    if g.empty:
        return pd.DataFrame(columns=["event_id", "label", "date", "competition"])
    g["label"] = [f"{d} · {config.EL_COMPETITIONS.get(c, c)} · {h} - {a}" for d, c, h, a in
                  zip(g["date"], g["competition"], g["home_team"], g["away_team"])]
    return g


def hint_line(sport, e, market, player_id):
    try:
        if sport == "football":
            if market == "OU":
                tl = float(e.get("tot_line", np.nan))
                return tl if np.isfinite(tl) else 2.5
            return {"TEAM_H": 1.5, "TEAM_A": 1.5, "HT_OU": 1.5}.get(market, 0.0)
        if sport == "basketball":
            r = q("SELECT details FROM basket_predictions WHERE game_id=? LIMIT 1", (e["event_id"],))
            d = json.loads(r["details"].iloc[0])
            v = {"HCP": -d["margin_mean"], "TOT": d["total_mean"], "TT_H": d["home_pts"], "TT_A": d["away_pts"]}[market]
            return float(np.floor(v) + 0.5)
        r = q("SELECT proj_mean FROM basket_prop_predictions WHERE game_id=? AND player_id=? AND stat=? LIMIT 1",
              (e["event_id"], player_id, market))
        return float(np.floor(r["proj_mean"].iloc[0]) + 0.5)
    except Exception:
        return 0.5


def eval_view(df):
    if df.empty:
        return df
    return pd.DataFrame({
        "ID": df["entry_id"], "Αγώνας": df["event_label"].fillna(df["event_id"]),
        "Αγορά": df["market"].map(lambda m: MARKET_LABEL.get(m, m)),
        "Επιλογή": [sel_label(m, s, p) for m, s, p in zip(df["market"], df["selection"], df["player_name"])],
        "Γραμμή": ["" if m in NO_LINE else f"{l:g}" for m, l in zip(df["market"], df["line"])],
        "Απόδοση": df["odds"].map(ofmt), "Βιβλίο": df["bookmaker"].fillna(""),
        "Πιθανότητα": df["p_eff"].map(pct), "Fair": df["fair_odds"].map(ofmt),
        "EV": df["ev"].map(lambda x: pct(x, True)), "EV συντηρ.": df["ev_cons"].map(lambda x: pct(x, True)),
        "Κατηγορία": df["value_class"].map(lambda v: VALUE_LABEL.get(v, v)), "Πηγή": df["source"].map(lambda s: SOURCE_LABEL.get(s, s) if s else "—"),
        "Κατάσταση πηγής": df["source_status"], "Γκανιότα": df["margin"].map(pct), "Ποιότητα": df["quality"],
        "Λόγοι": df["reasons"], "Προειδοποιήσεις": df["warnings"]})


def board_view(b):
    return pd.DataFrame({
        "Ώρα": b["commence_time"].map(athens), "Διοργ.": b["fd_code"],
        "Αγώνας": b["home_team"] + " - " + b["away_team"],
        "Pinnacle 1/X/2": [f"{x:.2f} / {y:.2f} / {z:.2f}" for x, y, z in zip(b["h"], b["d"], b["a"])],
        "Fair 1": (1 / b["p_h"]).map(ofmt), "Fair Χ": (1 / b["p_d"]).map(ofmt), "Fair 2": (1 / b["p_a"]).map(ofmt),
        "Γραμμή O/U": b["tot_line"].map(lambda x: f"{x:g}" if pd.notna(x) else "—"),
        "Fair Over": (1 / b["p_over"]).map(ofmt), "Fair Under": (1 / b["p_under"]).map(ofmt),
        "Τιμή από": b["snapshot_at"].map(athens)})


def basket_summary():
    p = q("""SELECT p.game_id, p.market, p.selection, p.line, p.prob, p.prob_low, p.prob_high, p.fair_odds,
                    p.confidence, p.details, g.game_date, g.competition, g.home_team, g.away_team
             FROM basket_predictions p JOIN basket_games g USING (game_id)
             WHERE g.played=0 AND g.game_date >= ?""", (date.today().isoformat(),))
    rows = []
    for _, d in p.groupby("game_id"):
        ml = d[(d["market"] == "ML") & (d["selection"] == "H")]
        if ml.empty:
            continue
        ml = ml.iloc[0]
        h = d[(d["market"] == "HCP") & (d["selection"] == "H")]
        t = d[(d["market"] == "TOT") & (d["selection"] == "O")]
        det = json.loads(ml["details"])
        rows.append({"Ημ/νία": ml["game_date"], "Διοργ.": config.EL_COMPETITIONS.get(ml["competition"], ml["competition"]),
                     "Αγώνας": f"{ml['home_team']} - {ml['away_team']}",
                     "Προβλ. σκορ": f"{det['home_pts']:.0f}-{det['away_pts']:.0f}", "P(1)": pct(ml["prob"]),
                     "Διάστημα P(1)": f"{pct(ml['prob_low'])} – {pct(ml['prob_high'])}", "Fair 1": ofmt(ml["fair_odds"]),
                     "Handicap 1": "—" if h.empty else (lambda r: f"{r['line']:+.1f} @ {r['fair_odds']:.2f}")(h.loc[(h["prob"] - 0.5).abs().idxmin()]),
                     "Σύνολο πόντων: Πάνω από (γραμμή @ σωστή απόδοση)": "—" if t.empty else (lambda r: f"O {r['line']} @ {r['fair_odds']:.2f}")(t.loc[(t["prob"] - 0.5).abs().idxmin()]),
                     "Confidence": ml["confidence"]})
    return pd.DataFrame(rows).sort_values("Ημ/νία") if rows else pd.DataFrame()


# ------------------------------------------------------------------ σελίδες
def page_daily():
    st.header("Σύνοψη ημέρας")
    st.caption("Στατιστική πληροφόρηση — όχι υπόσχεση κέρδους. Η αποχή είναι πάντα αποδεκτή επιλογή.")
    ev = ve.evaluate_all(U, D)
    n_val = int(ev["value_class"].isin(VALUE).sum()) if not ev.empty else 0
    s = bk.state(U, "real")
    c = st.columns(4)
    c[0].metric("Bankroll (πραγματικό)", f"€{s['bankroll']:.2f}", f"{s['pl']:+.2f}")
    c[1].metric("Διαθέσιμο σήμερα", f"€{s['remaining_today']:.2f}", f"όριο €{s['settings']['daily_cap']:.2f}", delta_color="off")
    c[2].metric("Επιλογές με πιθανό value", n_val)
    rem = oa.remaining(D)
    c[3].metric("Credits The Odds API", "—" if rem is None else rem)
    if n_val:
        st.subheader("Επιλογές με πιθανή ευκαιρία")
        st.dataframe(eval_view(ev[ev["value_class"].isin(VALUE)]), hide_index=True)
    else:
        st.info("Καμία καταχωρημένη επιλογή με value. Καταχώρισε αποδόσεις στο Value Finder.")
    st.subheader("Ποδόσφαιρο — σωστές αποδόσεις (επόμενες 3 ημέρες)")
    b = oa.board(D)
    if not b.empty:
        end = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        b = b[b["commence_time"] <= end]
    if b.empty:
        st.info("Δεν υπάρχουν τρέχουσες τιμές Pinnacle. Ανανέωση από το Value Finder ή τη σελίδα Data Sources.")
    else:
        st.dataframe(board_view(b), hide_index=True)
        st.caption("Αν η απόδοση της Novibet ξεπερνά τη fair απόδοση κατά ≥2% (και είναι ≤5), καταχώρισέ τη στο Value Finder.")
    st.subheader("Μπάσκετ — προβλέψεις μοντέλου")
    bs = basket_summary()
    if bs.empty:
        st.info("Καμία πρόβλεψη μπάσκετ για τις επόμενες ημέρες.")
    else:
        st.dataframe(bs, hide_index=True)
        st.caption("Μοντέλο μη επαληθευμένο έναντι αγοράς: value μόνο με περιθώριο ≥5%, πάντα ως «Potential».")


def page_value():
    st.header("Έλεγχος απόδοσης")
    st.caption(f"Καταχώρισε αποδόσεις της {ve.DEFAULT_BOOKMAKER}. Ποδόσφαιρο: σύγκριση με τη δίκαιη τιμή Pinnacle "
               "(1Χ2 και Over/Under στη γραμμή της Pinnacle). Μπάσκετ/props: σύγκριση με το μοντέλο (αυστηρότερο κατώφλι).")
    sport = SPORTS[st.radio("Άθλημα", list(SPORTS), horizontal=True)]
    if sport == "football":
        c = st.columns([2, 1])
        lg = c[0].selectbox("Ανανέωση τιμών Pinnacle για", list(oa.LEAGUES), format_func=lambda x: f"{x} (2 credits)")
        if c[1].button("Ανανέωση"):
            if not os.getenv(oa.KEY_ENV):
                st.error("Δεν υπάρχει ODDS_API_KEY.")
            else:
                with st.spinner("Λήψη…"):
                    st.success("; ".join(m for _, m in oa.refresh(D, leagues=[lg])))
    evs = football_events() if sport == "football" else basket_events()
    if evs.empty:
        st.info("Δεν υπάρχουν επερχόμενοι αγώνες με διαθέσιμη πρόβλεψη/τιμή αναφοράς.")
    else:
        i = st.selectbox("Αγώνας", evs.index, format_func=lambda k: evs.at[k, "label"])
        e = evs.loc[i]
        player_id = player_name = None
        ok = True
        if sport == "props":
            pl = q("SELECT DISTINCT player_id, player_name, team_code FROM basket_prop_predictions WHERE game_id=? "
                   "ORDER BY team_code, player_name", (e["event_id"],))
            if pl.empty:
                st.warning("Δεν υπάρχουν προβλέψεις props για αυτόν τον αγώνα.")
                ok = False
            else:
                j = st.selectbox("Παίκτης", pl.index, format_func=lambda k: f"{pl.at[k, 'player_name']} ({pl.at[k, 'team_code']})")
                player_id, player_name = pl.at[j, "player_id"], pl.at[j, "player_name"]
        if ok:
            market = st.selectbox("Αγορά", ve.SPORT_MARKETS[sport], format_func=lambda m: MARKET_LABEL.get(m, m))
            line = 0.0
            if market not in NO_LINE:
                line = st.number_input("Γραμμή" + (" (του γηπεδούχου)" if market in ("AH", "HCP") else ""),
                                       value=float(hint_line(sport, e, market, player_id)),
                                       step=0.25 if sport == "football" else 0.5, format="%.2f")
                if sport == "football" and market == "OU" and pd.notna(e.get("tot_line")):
                    st.caption(f"Η Pinnacle προσφέρει γραμμή {e['tot_line']:g}. Άλλες γραμμές δεν αξιολογούνται.")
                if sport == "football" and market not in ("OU",):
                    st.caption("Για αυτή την αγορά δεν υπάρχει τιμή αναφοράς Pinnacle — θα εμφανιστεί μόνο ανάλυση.")
            odds_in = {}
            if market == "CS":
                score = st.text_input("Σκορ (π.χ. 2-1)", "1-0")
                odds_in[score] = st.number_input("Απόδοση", 0.0, 1000.0, 0.0, 0.01, format="%.2f")
            else:
                sels = sorted(ve.OUTCOME_SETS[market], key=lambda s: SEL_ORDER.get(s, 9))
                cols = st.columns(len(sels))
                for c, s in zip(cols, sels):
                    odds_in[s] = c.number_input(sel_label(market, s, player_name), 0.0, 1000.0, 0.0, 0.01,
                                                format="%.2f", key=f"o_{sport}_{market}_{s}")
            book = st.text_input("Bookmaker", ve.DEFAULT_BOOKMAKER)
            if st.button("Καταχώριση αποδόσεων", type="primary"):
                n, errs = 0, []
                for s, o in odds_in.items():
                    if o and o > 1.0:
                        ln = -line if (market in ("AH", "HCP") and s == "A") else line
                        try:
                            ve.add_odds(U, sport, e["event_id"], market, s, o, line=ln, event_label=e["label"],
                                        event_date=e["date"], competition=e["competition"], player_id=player_id,
                                        player_name=player_name, bookmaker=book)
                            n += 1
                        except ValueError as ex:
                            errs.append(str(ex))
                if n:
                    st.success(f"Καταχωρίστηκαν {n} αποδόσεις.")
                for x in errs:
                    st.error(x)
    st.divider()
    ev = ve.evaluate_all(U, D)
    if ev.empty:
        st.info("Καμία καταχώριση ακόμα.")
        return
    st.subheader("Αξιολόγηση")
    if not ev["value_class"].isin(VALUE).any():
        st.info("Καμία επιλογή δεν έχει αρκετό value. Η αποχή είναι αποδεκτή επιλογή.")
    only = st.checkbox("Μόνο επιλογές με πιθανό value")
    st.dataframe(eval_view(ev[ev["value_class"].isin(VALUE)] if only else ev), hide_index=True)
    st.subheader("Καταγραφή στοιχήματος")
    k = st.selectbox("Επιλογή", ev.index, format_func=lambda i: (
        f"#{ev.at[i, 'entry_id']} · {ev.at[i, 'event_label']} · {MARKET_LABEL.get(ev.at[i, 'market'])} "
        f"{sel_label(ev.at[i, 'market'], ev.at[i, 'selection'], nn(ev.at[i, 'player_name']))} @ {ev.at[i, 'odds']:.2f} · {VALUE_LABEL.get(ev.at[i, 'value_class'], ev.at[i, 'value_class'])}"))
    r = ev.loc[k]
    kind = st.radio("Είδος", ["paper", "real"], horizontal=True,
                    format_func=lambda x: {"paper": "Paper (χωρίς χρήματα)", "real": "Πραγματικό"}[x])
    sug, why = bk.suggest_stake(r["p_cons"], r["push"], r["odds"], bk.state(U, kind), r["value_class"])
    st.caption(f"Προτεινόμενο ποσό: €{sug:.2f} — {why}")
    if kind == "real" and r["value_class"] != "Strong Value":
        st.warning("Η επιλογή δεν είναι «Strong Value». Προτείνεται paper bet μέχρι να επαληθευτεί η πηγή με CLV.")
    stake = st.number_input("Ποσό (€)", min_value=0.0, value=float(sug if kind == "real" else (sug or 1.0)), step=0.1, format="%.2f")
    c = st.columns(2)
    if c[0].button("Καταγραφή στοιχήματος"):
        try:
            bk.place_bet(U, kind, r["odds"], stake, entry_id=int(r["entry_id"]), sport=r["sport"], event_id=r["event_id"],
                         event_label=nn(r["event_label"]), event_date=nn(r["event_date"]), competition=nn(r["competition"]),
                         market=r["market"], selection=r["selection"], line=float(r["line"]), player_id=nn(r["player_id"]),
                         player_name=nn(r["player_name"]), bookmaker=nn(r["bookmaker"]), model=nn(r["source"]),
                         model_prob=nn(r["p_eff"]), ev=nn(r["ev"]), value_class=r["value_class"])
            st.success("Καταγράφηκε.")
        except ValueError as ex:
            st.error(str(ex))
    if c[1].button("Διαγραφή καταχώρισης"):
        ve.delete_odds(U, int(r["entry_id"]))
        st.rerun()


def page_combo():
    st.header("Φτιάξε δικό σου παρολί")
    st.info("Τα μονά στοιχήματα προτιμώνται. Επιλογές από τον ίδιο αγώνα δεν συνδυάζονται, γιατί είναι συσχετισμένες.")
    ev = ve.evaluate_all(U, D)
    ok = ev[np.isfinite(ev["p_eff"].astype(float))] if not ev.empty else ev
    if ok.empty:
        st.info("Χρειάζονται καταχωρημένες αποδόσεις με πρόβλεψη (Value Finder).")
        return
    picks = st.multiselect("Σκέλη", ok.index, format_func=lambda i: (
        f"#{ok.at[i, 'entry_id']} · {ok.at[i, 'event_label']} · {MARKET_LABEL.get(ok.at[i, 'market'])} "
        f"{sel_label(ok.at[i, 'market'], ok.at[i, 'selection'], nn(ok.at[i, 'player_name']))} @ {ok.at[i, 'odds']:.2f}"))
    if len(picks) < 2:
        return
    rows = ok.loc[picks]
    legs = [dict(event_id=r["event_id"], p_eff=float(r["p_eff"]), p_cons=float(r["p_cons"]), push=float(r["push"]),
                 odds=float(r["odds"]), value_class=r["value_class"], competition=nn(r["competition"]),
                 event_date=nn(r["event_date"])) for _, r in rows.iterrows()]
    res = ce.build_combo(legs)
    if not res["ok"]:
        st.error(res["reason"])
        return
    c = st.columns(5)
    c[0].metric("Συνδυαστική απόδοση", ofmt(res["combined_odds"]))
    c[1].metric("Πιθανότητα", pct(res["p_all"]))
    c[2].metric("Fair απόδοση", ofmt(res["fair_odds"]))
    c[3].metric("EV", pct(res["ev"], True))
    c[4].metric("EV συντηρητικό", pct(res["ev_cons"], True))
    for w in res["warnings"]:
        st.warning(w)
    stake = st.number_input("Ποσό paper bet (€)", 0.1, 100.0, 1.0, 0.1)
    if st.button("Καταγραφή ως paper bet"):
        settle_legs = [dict(sport=r["sport"], event_id=r["event_id"], market=r["market"], selection=r["selection"],
                            line=float(r["line"]), odds=float(r["odds"]), player_id=nn(r["player_id"]))
                       for _, r in rows.iterrows()]
        bk.place_bet(U, "paper", res["combined_odds"], stake, sport="combo", event_id="COMBO", market="COMBO",
                     selection=f"{len(legs)} σκέλη", model_prob=res["p_all"], ev=res["ev"],
                     value_class="Συνδυασμός", combo_legs=json.dumps(settle_legs))
        st.success("Καταγράφηκε.")


def page_bankroll():
    st.header("Ταμείο & στοιχήματα")
    st.caption("Κανόνες: ¼ Kelly με συντηρητική πιθανότητα · έως 2% του bankroll ανά στοίχημα · ημερήσιο όριο "
               "(όριο, όχι υποχρέωση) · το ποσό μικραίνει μετά από ζημιές — ποτέ κυνήγι ζημιών.")
    if st.button("Εκκαθάριση τώρα"):
        n, m = bk.settle_open(U, D), bk.update_clv(U, D)
        st.success(f"Εκκαθαρίστηκαν {n} στοιχήματα · CLV σε {m}.")
    for tab, kind in zip(st.tabs(["Πραγματικά", "Paper"]), ["real", "paper"]):
        with tab:
            s, eq = bk.stats(U, kind)
            stt = bk.state(U, kind)
            c = st.columns(4)
            c[0].metric("Bankroll", f"€{stt['bankroll']:.2f}", f"{stt['pl']:+.2f}")
            c[1].metric("ROI / Yield", f"{pct(s['roi'], True)} / {pct(s['yield_'], True)}")
            c[2].metric("Επιτυχία", pct(s["win_pct"]), f"{s['settled']} κλειστά · {s['open']} ανοιχτά", delta_color="off")
            c[3].metric("Μέγιστο drawdown", f"€{s['max_dd']:.2f}", pct(s["max_dd_pct"]), delta_color="off")
            c = st.columns(3)
            c[0].metric("Μέσο CLV", pct(s["avg_clv"], True), f"{s['n_clv']} στοιχήματα", delta_color="off")
            c[1].metric("Έκθεση σήμερα", f"€{stt['today_exposure']:.2f}")
            c[2].metric("Ανοιχτά ποσά", f"€{stt['open_stakes']:.2f}")
            if not eq.empty:
                st.line_chart(eq.set_index("settled_at")["bankroll"])
            b = ve._q(U, "SELECT * FROM bets WHERE kind=? ORDER BY bet_id DESC", (kind,))
            if not b.empty:
                view = b[["bet_id", "created_at", "event_label", "market", "selection", "line", "odds", "stake", "status",
                          "return_amount", "clv", "value_class", "bookmaker"]].copy()
                view["market"] = view["market"].map(lambda m: MARKET_LABEL.get(m, m))
                st.dataframe(view, hide_index=True)
                op = b[b["status"] == "open"]
                if not op.empty:
                    with st.expander("Χειροκίνητη εκκαθάριση"):
                        bid = st.selectbox("Στοίχημα", op["bet_id"], key=f"ms_{kind}")
                        status = st.selectbox("Αποτέλεσμα", ["won", "lost", "void", "half_won", "half_lost"], key=f"mr_{kind}")
                        if st.button("Αποθήκευση", key=f"mb_{kind}"):
                            bk.set_result(U, int(bid), status)
                            st.rerun()
                by = st.selectbox("Ανάλυση ανά", ["market", "competition", "value_class", "bookmaker", "model", "sport"], key=f"by_{kind}")
                st.dataframe(bk.breakdown(U, kind, by))
    with st.expander("Ρυθμίσεις"):
        s = bk.get_settings(U)
        vals = {"start_bankroll": st.number_input("Αρχικό bankroll (€)", 1.0, 1e6, s["start_bankroll"], 1.0),
                "daily_cap": st.number_input("Ημερήσιο ανώτατο όριο (€)", 0.0, 1e6, s["daily_cap"], 0.5),
                "max_stake_pct": st.number_input("Ανώτατο ανά στοίχημα (% bankroll)", 0.1, 5.0, s["max_stake_pct"] * 100, 0.1) / 100,
                "kelly_fraction": st.number_input("Κλάσμα Kelly", 0.01, 0.5, s["kelly_fraction"], 0.05)}
        if st.button("Αποθήκευση ρυθμίσεων"):
            try:
                for k_, v in vals.items():
                    bk.set_setting(U, k_, v)
                st.success("Αποθηκεύτηκαν.")
            except ValueError as ex:
                st.error(str(ex))
    with st.expander("Αντίγραφα ασφαλείας (CSV)"):
        st.download_button("Λήψη στοιχημάτων", bk.export_csv(U, "bets"), "betiq_bets.csv", "text/csv")
        st.download_button("Λήψη αποδόσεων", bk.export_csv(U, "odds_entries"), "betiq_odds.csv", "text/csv")
        table = st.selectbox("Εισαγωγή σε", ["bets", "odds_entries"])
        f = st.file_uploader("Αρχείο CSV", type="csv")
        if f is not None and st.button("Εισαγωγή"):
            st.success(f"Προστέθηκαν {bk.import_csv(U, table, f.getvalue())} γραμμές (τα διπλά παραλείπονται).")


def page_props():
    st.header("Στατιστικά παικτών μπάσκετ")
    st.caption("Ρυθμός ανά λεπτό × προβλεπόμενα λεπτά, αρνητική διωνυμική κατανομή. Μη επαληθεύσιμο έναντι αγοράς. "
               "Γνωστή απόκλιση: το P(Over) σε Πόντους/PRA βγαίνει ~1.5–2 μονάδες χαμηλότερα από την πραγματικότητα.")
    g = basket_events()
    have = set(q("SELECT DISTINCT game_id FROM basket_prop_predictions")["game_id"]) if not g.empty else set()
    g = g[g["event_id"].isin(have)] if not g.empty else g
    if g.empty:
        st.info("Δεν υπάρχουν προβλέψεις props για τις επόμενες ημέρες.")
        return
    i = st.selectbox("Αγώνας", g.index, format_func=lambda k: g.at[k, "label"])
    gid = g.at[i, "event_id"]
    rows = q("SELECT player_id, player_name, team_code, stat, proj_mean, confidence, n_games, details "
             "FROM basket_prop_predictions WHERE game_id=? GROUP BY player_id, stat", (gid,))
    rows["d"] = rows["details"].map(json.loads)
    pts = rows[rows["stat"] == "PTS"].copy()
    st.dataframe(pd.DataFrame({
        "Παίκτης": pts["player_name"], "Ομάδα": pts["team_code"], "Λεπτά (προβλ.)": pts["d"].map(lambda d: round(d["proj_min"], 1)),
        "Πόντοι (προβλ.)": pts["proj_mean"].round(1), "ΜΟ": pts["d"].map(lambda d: round(d["avg"], 1)),
        "Τελ. 5": pts["d"].map(lambda d: round(d["l5"], 1)), "Αγώνες": pts["n_games"], "Confidence": pts["confidence"],
        "Σημειώσεις": pts["d"].map(lambda d: "; ".join(d["flags"]))}).sort_values("Πόντοι (προβλ.)", ascending=False), hide_index=True)
    pl = rows.drop_duplicates("player_id").reset_index(drop=True)
    j = st.selectbox("Παίκτης", pl.index, format_func=lambda k: f"{pl.at[k, 'player_name']} ({pl.at[k, 'team_code']})")
    me = rows[rows["player_id"] == pl.at[j, "player_id"]]
    st.dataframe(pd.DataFrame({
        "Στατιστικό": me["stat"].map(lambda s: MARKET_LABEL.get(s, s)), "Πρόβλεψη": me["proj_mean"].round(2),
        "ΜΟ σεζόν": me["d"].map(lambda d: round(d["avg"], 2)), "Τελ. 5": me["d"].map(lambda d: round(d["l5"], 2)),
        "Τελ. 10": me["d"].map(lambda d: round(d["l10"], 2)), "Διάμεσος": me["d"].map(lambda d: d["median"]),
        "Τυπ. απόκλιση": me["d"].map(lambda d: round(d["std"], 2)), "CV (σταθερότητα)": me["d"].map(lambda d: d["cv"]),
        "Αγώνες": me["n_games"]}), hide_index=True)
    c = st.columns(3)
    stat = c[0].selectbox("Στατιστικό", list(me["stat"]), format_func=lambda s: MARKET_LABEL.get(s, s))
    d = me[me["stat"] == stat]["d"].iloc[0]
    line = c[1].number_input("Γραμμή", 0.0, 100.0, float(np.floor(d["mean"]) + 0.5), 0.5)
    o, pu, u = pp.dist_probs(float(d["mean"]), float(d["ratio"]), line)
    c[2].metric("P(Over) / P(Under)", f"{o:.1%} / {u:.1%}", f"fair {ofmt(1 / o if o else np.nan)} / {ofmt(1 / u if u else np.nan)}", delta_color="off")


def league_table(m):
    if m.empty:
        return pd.DataFrame()
    h = pd.DataFrame({"Ομάδα": m["home_team"], "Ν": m["result"].eq("H"), "Ι": m["result"].eq("D"), "Η": m["result"].eq("A"),
                      "ΓΥ": m["home_goals"], "ΓΚ": m["away_goals"], "Β": m["result"].map({"H": 3, "D": 1, "A": 0}), "home": 1})
    a = pd.DataFrame({"Ομάδα": m["away_team"], "Ν": m["result"].eq("A"), "Ι": m["result"].eq("D"), "Η": m["result"].eq("H"),
                      "ΓΥ": m["away_goals"], "ΓΚ": m["home_goals"], "Β": m["result"].map({"A": 3, "D": 1, "H": 0}), "home": 0})
    t = pd.concat([h, a])
    g = t.groupby("Ομάδα").agg(Αγ=("Β", "size"), Ν=("Ν", "sum"), Ι=("Ι", "sum"), Η=("Η", "sum"), ΓΥ=("ΓΥ", "sum"),
                               ΓΚ=("ΓΚ", "sum"), Β=("Β", "sum"))
    g["Δ"] = g["ΓΥ"] - g["ΓΚ"]
    g["Β/αγ εντός"] = t[t["home"] == 1].groupby("Ομάδα")["Β"].mean().round(2)
    g["Β/αγ εκτός"] = t[t["home"] == 0].groupby("Ομάδα")["Β"].mean().round(2)
    g = g.sort_values(["Β", "Δ", "ΓΥ"], ascending=False).reset_index()
    g.insert(0, "#", range(1, len(g) + 1))
    return g


@st.cache_resource(ttl=6 * 3600, show_spinner="Εκτίμηση Dixon-Coles…")
def dc_fit(code, day):
    conn = storage.connect()
    try:
        train = fm.load_played(conn, code, day, fm.TRAIN_DAYS)
        return fm.fit_dixon_coles(train) if len(train) >= fm.MIN_LEAGUE_MATCHES else None
    finally:
        conn.close()


def map_team(fit, name):
    s, t = max((oa._sim(name, t), t) for t in fit.teams)
    return t if s >= 0.85 else None


def page_football():
    st.header("Ανάλυση ποδοσφαίρου")
    comps = q("SELECT competition_code, country, competition_name, COUNT(*) AS n FROM football_matches "
              "WHERE status='played' GROUP BY 1, 2, 3 ORDER BY 2, 3")
    if comps.empty:
        st.warning("Δεν υπάρχουν δεδομένα.")
        return
    labels = [f"{r.country} — {r.competition_name} ({r.competition_code})" for r in comps.itertuples()]
    i = st.selectbox("Διοργάνωση", range(len(comps)), format_func=lambda k: labels[k])
    code = comps["competition_code"][i]
    t1, t2, t3 = st.tabs(["Επερχόμενοι αγώνες", "Βαθμολογία & στατιστικά", "Αποτελέσματα"])
    with t1:
        b = oa.board(D)
        b = b[b["fd_code"] == code].reset_index(drop=True) if not b.empty else b
        if b.empty:
            st.info("Δεν υπάρχουν τρέχουσες τιμές Pinnacle (καλύπτονται: " + ", ".join(oa.LEAGUES) + ").")
        else:
            st.dataframe(board_view(b), hide_index=True)
            j = st.selectbox("Ανάλυση αγώνα", b.index, format_func=lambda k: f"{b.at[k, 'home_team']} - {b.at[k, 'away_team']}")
            row = b.loc[j]
            st.markdown("**Dixon-Coles — μόνο ανάλυση.** Στο backtest το μοντέλο δεν ξεπέρασε την αγορά, "
                        "γι' αυτό δεν χρησιμοποιείται για value.")
            fit = dc_fit(code, date.today().isoformat())
            h = map_team(fit, row["home_team"]) if fit else None
            a = map_team(fit, row["away_team"]) if fit else None
            if not (h and a):
                st.info("Ανεπαρκή δεδομένα ή μη αντιστοίχιση ονομάτων ομάδων.")
            else:
                lam, mu, mk = fm.fixture_markets(fit, h, a)
                gp = {(x["market"], x["selection"], x["line"]): x["prob"] for x in mk}
                c = st.columns(4)
                c[0].metric("Αναμενόμενα γκολ", f"{lam:.2f} – {mu:.2f}")
                c[1].metric("Dixon-Coles 1/Χ/2", f"{gp[('1X2', 'H', 0.0)]:.0%} / {gp[('1X2', 'D', 0.0)]:.0%} / {gp[('1X2', 'A', 0.0)]:.0%}")
                c[2].metric("Pinnacle 1/Χ/2", f"{row['p_h']:.0%} / {row['p_d']:.0%} / {row['p_a']:.0%}" if pd.notna(row.get("p_h")) else "—")
                c[3].metric("Over 2.5 / Goal-Goal", f"{gp[('OU', 'O', 2.5)]:.0%} / {gp[('BTTS', 'Y', 0.0)]:.0%}")
                cs = [(x["selection"], x["prob"]) for x in mk if x["market"] == "CS"][:5]
                st.caption("Πιθανότερα σκορ: " + " · ".join(f"{s} ({p:.0%})" for s, p in cs))
    with t2:
        seasons = q("SELECT DISTINCT season FROM football_matches WHERE competition_code=? AND status='played' "
                    "ORDER BY season DESC", (code,))["season"].tolist()
        season = st.selectbox("Σεζόν", seasons)
        m = q("SELECT * FROM football_matches WHERE competition_code=? AND season=? AND status='played'", (code, season))
        st.dataframe(league_table(m), hide_index=True)
        st.caption("Υπολογισμένη από τα αποτελέσματα — χωρίς αφαιρέσεις βαθμών ή play-offs.")
        rows = []
        for label, (hc, ac) in {"Γκολ": ("home_goals", "away_goals"), "Σουτ": ("home_shots", "away_shots"),
                                "Σουτ εστίας": ("home_sot", "away_sot"), "Κόρνερ": ("home_corners", "away_corners"),
                                "Κίτρινες": ("home_yellow", "away_yellow"), "Φάουλ": ("home_fouls", "away_fouls")}.items():
            v = m[[hc, ac]].dropna()
            rows.append({"Στατιστικό": label, "Ανά αγώνα — γηπεδούχοι": round(v[hc].mean(), 2) if len(v) else None,
                         "Ανά αγώνα — φιλοξενούμενοι": round(v[ac].mean(), 2) if len(v) else None,
                         "Ανά αγώνα — και οι δύο μαζί": round((v[hc] + v[ac]).mean(), 2) if len(v) else None, "Αγώνες στο δείγμα": len(v)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with t3:
        m = q("SELECT match_date, home_team, home_goals, away_goals, away_team, ht_home_goals, ht_away_goals, home_shots, "
              "away_shots, home_corners, away_corners, qc_flags FROM football_matches WHERE competition_code=? "
              "AND status='played' ORDER BY match_date DESC LIMIT 60", (code,))
        st.dataframe(m, hide_index=True)


def page_basketball():
    st.header("Ανάλυση μπάσκετ")
    bs = basket_summary()
    st.subheader("Επερχόμενοι αγώνες")
    if bs.empty:
        st.info("Καμία πρόβλεψη για τις επόμενες ημέρες.")
    else:
        st.dataframe(bs, hide_index=True)
    st.caption("Μοντέλο: ratings επίθεσης/άμυνας ανά 100 κατοχές και pace (ridge). Walk-forward σε 734 αγώνες: "
               "καλύτερο από τον κανόνα «κερδίζει ο γηπεδούχος». Χωρίς σύγκριση με αγορά (δεν υπάρχουν δωρεάν ιστορικές αποδόσεις).")
    cs = q("SELECT DISTINCT competition, season FROM basket_games ORDER BY competition, season DESC")
    if cs.empty:
        return
    i = st.selectbox("Ratings για", range(len(cs)), format_func=lambda k: f"{config.EL_COMPETITIONS.get(cs.competition[k], cs.competition[k])} {cs.season[k]}-{(int(cs.season[k]) + 1) % 100:02d}")
    comp, season = cs["competition"][i], int(cs["season"][i])
    tg = q("SELECT * FROM basket_team_games WHERE competition=? AND season=?", (comp, season))
    games = q("SELECT * FROM basket_games WHERE competition=? AND season=?", (comp, season))
    if tg.empty:
        st.info("Δεν υπάρχουν box scores.")
        return
    names = pd.concat([games[["home_code", "home_team"]].set_axis(["c", "n"], axis=1),
                       games[["away_code", "away_team"]].set_axis(["c", "n"], axis=1)]).dropna().drop_duplicates("c").set_index("c")["n"]
    tg["win"] = (tg["pts"] > tg["opp_pts"]).astype(int)
    s = tg.groupby("team_code").agg(Αγώνες=("game_id", "count"), Νίκες=("win", "sum"), pts=("pts", "sum"),
                                    opp=("opp_pts", "sum"), poss=("pace", "sum"))
    s["Pace"] = (s["poss"] / s["Αγώνες"]).round(1)
    s["ORtg"] = (100 * s["pts"] / s["poss"]).round(1)
    s["DRtg"] = (100 * s["opp"] / s["poss"]).round(1)
    s["Net"] = (s["ORtg"] - s["DRtg"]).round(1)
    s.insert(0, "Ομάδα", s.index.map(lambda c: names.get(c, c)))
    st.dataframe(s.drop(columns=["pts", "opp", "poss"]).sort_values("Net", ascending=False), hide_index=True)


BACKTEST_MD = """
| Έλεγχος | Αποτέλεσμα | Απόφαση |
|---|---|---|
| Dixon-Coles / Elo έναντι Pinnacle closing (2.790 αγώνες, 6 πρωταθλήματα) | Χειρότερα και στα 6 · CLV −6% | Μόνο ανάλυση |
| bet365 έναντι δίκαιης τιμής Pinnacle (≈8.000 αγώνες) | ROI θετικό αλλά όχι στατιστικά σημαντικό · CLV ≈ 0 | Τιμή αναφοράς, «Σε αξιολόγηση» |
| Αφαίρεση γκανιότας | Η μέθοδος power ήταν η πιο ακριβής | Power |
| Αποδόσεις > 5 | Ασταθή αποτελέσματα | Εκτός value |
| Betfair pre-closing (football-data) | Αναξιόπιστες | Δεν χρησιμοποιούνται |
| Betfair closing | Ίδια ακρίβεια με Pinnacle closing | Μέτρο CLV |
| Μπάσκετ, ομάδες (734 αγώνες walk-forward) | Καλύτερο από απλούς κανόνες | Μη επαληθεύσιμο έναντι αγοράς |
| Player props (~13.700 εμφανίσεις) | Ελαφρώς καλύτερο από τον μέσο όρο σεζόν | Μη επαληθεύσιμο έναντι αγοράς |

Το «Strong Value» ενεργοποιείται αυτόματα όταν μια πηγή δείξει θετικό CLV σε ≥100 δικά σου στοιχήματα (real ή paper).
"""


def page_perf():
    st.header("Πόσο αξιόπιστα είναι τα μοντέλα")
    st.subheader("Κατάσταση πηγών πιθανότητας")
    st.dataframe(pd.DataFrame([{"Πηγή": SOURCE_LABEL.get(m, m), "Κατάσταση": ve.STATUS_LABEL.get(s, s), "Σημείωση": n}
                               for m in ve.MODEL_STATUS for s, n in [ve.source_status(m, U)]]), hide_index=True)
    st.subheader("Τι έδειξαν τα backtests")
    st.markdown(BACKTEST_MD)
    st.subheader("Τα δικά σου στοιχήματα ανά πηγή")
    for kind, lbl in (("real", "Πραγματικά"), ("paper", "Paper")):
        st.markdown(f"**{lbl}**")
        bd = bk.breakdown(U, kind, "model")
        st.dataframe(bd) if not bd.empty else st.caption("Κανένα κλειστό στοίχημα ακόμα.")


def page_data():
    st.header("Πηγές δεδομένων")
    rem = oa.remaining(D)
    st.metric("Credits The Odds API (μήνας)", "—" if rem is None else rem)
    t = st.tabs(["Πηγές", "Ποιότητα — Ποδόσφαιρο", "Ποιότητα — Μπάσκετ", "Ιστορικό ενημερώσεων", "Ενημέρωση"])
    with t[0]:
        src = pd.DataFrame(config.SOURCES)
        st.dataframe(src, hide_index=True)
        st.caption("Επιπλέον: The Odds API — τρέχουσες αποδόσεις Pinnacle (δωρεάν κλειδί, 500 credits/μήνα), "
                   "μόνο ως τιμή αναφοράς.")
        st.dataframe(pd.DataFrame(config.STATIC_COVERAGE, columns=["Άθλημα", "Διοργάνωση", "Επίπεδο", "Λεπτομέρειες"]), hide_index=True)
    with t[1]:
        st.dataframe(q("SELECT * FROM quality_football"), hide_index=True)
    with t[2]:
        st.dataframe(q("SELECT * FROM quality_basketball"), hide_index=True)
    with t[3]:
        st.dataframe(q("SELECT run_id, source_id, scope, started_at, status, rows_written, message FROM ingestion_log "
                       "ORDER BY run_id DESC LIMIT 300"), hide_index=True)
    with t[4]:
        st.warning("Online, οι μόνιμες ενημερώσεις γίνονται αυτόματα. Εδώ γίνονται χειροκίνητες ενημερώσεις.")
        what = st.selectbox("Τι να ενημερωθεί", ["Pinnacle — όλα τα πρωταθλήματα (12 credits)",
                                                 "Ποδόσφαιρο — αποτελέσματα τρέχουσας σεζόν",
                                                 "Μπάσκετ — τρέχουσα σεζόν και προβλέψεις"])
        if st.button("Εκτέλεση"):
            import data_collector
            with st.spinner("Ενημέρωση… (μπορεί να πάρει μερικά λεπτά)"):
                if what.startswith("Pinnacle"):
                    st.success("; ".join(f"{c}: {m}" for c, m in oa.refresh(D)))
                elif what.startswith("Ποδόσφαιρο"):
                    data_collector.main(["--football", "--seasons", config.FD_CURRENT_SEASON, "--leagues", *oa.LEAGUES])
                    oa.link_events(D)
                    st.success("Ολοκληρώθηκε.")
                else:
                    import basketball_models
                    import player_props
                    data_collector.main(["--basketball", "--el-seasons", str(config.EL_CURRENT_SEASON)])
                    basketball_models.main([])
                    player_props.main([])
                    st.success("Ολοκληρώθηκε.")


import recommend as rc

LEAGUE_NAME = {"E0": "Premier League", "D1": "Bundesliga", "SP1": "La Liga", "I1": "Serie A", "F1": "Ligue 1",
               "G1": "Super League"}
REC_STATUS = {"open": "⏳ Σε εξέλιξη", "won": "✅ Κέρδος", "lost": "❌ Χάθηκε", "void": "↩️ Επιστροφή"}


GLOSSARY = """
- **Σωστή τιμή / fair odds**: η απόδοση χωρίς το κέρδος του bookmaker (από την Pinnacle).
- **Value**: όταν ένας bookmaker πληρώνει περισσότερο από τη σωστή τιμή.
- **EV (αναμενόμενη απόδοση)**: πόσο κερδίζεις ή χάνεις κατά μέσο όρο ανά €1, αν το ίδιο στοίχημα παιζόταν πολλές φορές.
- **CLV (ποιότητα τιμής)**: πόσο καλύτερη ήταν η απόδοσή σου από την τελική απόδοση λίγο πριν τον αγώνα. Θετικό = καλό σημάδι.
- **ROI / Yield**: κέρδος ως ποσοστό του αρχικού ταμείου / του συνολικού ποσού που παίχτηκε.
- **Γκανιότα**: το κέρδος που κρατάει ο bookmaker μέσα στις αποδόσεις.
- **Paper bet**: στοίχημα που καταγράφεται χωρίς χρήματα, για δοκιμή.
- **Kelly**: κανόνας για το πόσο να ποντάρεις· εδώ χρησιμοποιείται πολύ συντηρητικά (¼).
- **Drawdown**: η μεγαλύτερη πτώση του ταμείου από το υψηλότερο σημείο του.
- **Brier / LogLoss**: μετρήσεις ακρίβειας πιθανοτήτων (μικρότερο = καλύτερο).
- **Push / Void**: επιστροφή του ποσού (ούτε κέρδος ούτε ζημιά).
- **1Χ2**: νίκη γηπεδούχου / ισοπαλία / νίκη φιλοξενούμενου · **DNB**: χωρίς ισοπαλία · **BTTS / Goal-Goal**: σκοράρουν και οι δύο · **AH**: ασιατικό handicap.
- **Pace / ORtg / DRtg (μπάσκετ)**: κατοχές ανά αγώνα / πόντοι που βάζει / πόντοι που δέχεται ανά 100 κατοχές.
- **xG**: αναμενόμενα γκολ με βάση την ποιότητα των ευκαιριών.
"""


def gr_when(s):
    return s.map(athens)


def _fd_name(code, name):
    teams = q("SELECT DISTINCT home_team AS t FROM football_matches WHERE competition_code=? AND match_date >= ?",
              (code, (date.today() - timedelta(days=400)).isoformat()))["t"]
    if teams.empty:
        return None
    s, best = max((oa._sim(name, x), x) for x in teams)
    return best if s >= 0.85 else None


def _team_block(code, team, home):
    m = q("SELECT * FROM football_matches WHERE competition_code=? AND status='played' AND (home_team=? OR away_team=?) "
          "ORDER BY match_date DESC LIMIT 60", (code, team, team))
    if m.empty:
        return None, None
    is_h = (m["home_team"] == team).to_numpy()
    m = m.assign(gf=np.where(is_h, m["home_goals"], m["away_goals"]), ga=np.where(is_h, m["away_goals"], m["home_goals"]),
                 corners=np.where(is_h, m["home_corners"], m["away_corners"]),
                 yellow=np.where(is_h, m["home_yellow"], m["away_yellow"]),
                 sot=np.where(is_h, m["home_sot"], m["away_sot"]), at_home=is_h,
                 opp=np.where(is_h, m["away_team"], m["home_team"]))
    form = []
    for r in m.head(5).itertuples():
        icon = "✅" if r.gf > r.ga else "➖" if r.gf == r.ga else "❌"
        form.append(f"{icon} {int(r.gf)}-{int(r.ga)} {'εντός' if r.at_home else 'εκτός'} με {r.opp}")
    s = m[m["season"] == m["season"].iloc[0]]
    v = s[s["at_home"] == home]
    where = "στην έδρα του" if home else "εκτός έδρας"
    stats = pd.DataFrame({"Στοιχείο": ["Αγώνες φέτος", "Γκολ που βάζει ανά αγώνα", "Γκολ που δέχεται ανά αγώνα",
                                       f"Γκολ που βάζει {where}", f"Γκολ που δέχεται {where}", "Κόρνερ ανά αγώνα",
                                       "Κίτρινες κάρτες ανά αγώνα", "Σουτ στην εστία ανά αγώνα"],
                          "Τιμή": [len(s), round(s["gf"].mean(), 2), round(s["ga"].mean(), 2),
                                   round(v["gf"].mean(), 2) if len(v) else "—", round(v["ga"].mean(), 2) if len(v) else "—",
                                   round(s["corners"].mean(), 1), round(s["yellow"].mean(), 1), round(s["sot"].mean(), 1)]})
    return form, stats


def basket_info_panel(r):
    import basket_info as bi
    g = bi.link_game(D, r["event_id"], r["home_team"], r["away_team"], r["commence_time"])
    if g is None:
        st.info("Δεν βρέθηκε ο αγώνας στα επίσημα δεδομένα της EuroLeague.")
        return
    pred = bi.prediction(D, g["game_id"])
    pm = ve.devig_power([r["h"], r["a"]]) if pd.notna(r.get("h")) and pd.notna(r.get("a")) else None
    c = st.columns(3)
    if pred:
        c[0].metric("Προβλεπόμενο σκορ (μοντέλο BETIQ)", f"{pred['home_pts']:.0f} - {pred['away_pts']:.0f}")
        c[1].metric(f"Πιθανότητα νίκης {r['home_team']} (μοντέλο)", f"{pred['p_home']:.0%}")
    if pm is not None:
        c[2].metric(f"Πιθανότητα νίκης {r['home_team']} (αγορά)", f"{pm[0]:.0%}")
    cols = st.columns(2)
    for col, code, name, home in ((cols[0], g["home_code"], r["home_team"], True), (cols[1], g["away_code"], r["away_team"], False)):
        s = bi.team_summary(D, g["competition"], int(g["season"]), code)
        col.markdown(f"### {name}")
        if s is None:
            col.write("Χωρίς στοιχεία φέτος.")
            continue
        col.markdown(f"Ρεκόρ σεζόν: **{s['w']} νίκες – {s['l']} ήττες** ({'γηπεδούχος' if home else 'φιλοξενούμενη'})")
        col.markdown("Τελευταίοι 5 αγώνες:<br>" + "<br>".join(s["form"]), unsafe_allow_html=True)
        col.dataframe(s["table"], hide_index=True)
        col.markdown("**Βασικοί παίκτες** (μέσοι όροι τελευταίων 5 αγώνων)")
        col.dataframe(bi.top_players(D, g["competition"], int(g["season"]), code), hide_index=True)
        ab = bi.absences(D, g["competition"], int(g["season"]), code)
        if ab:
            col.warning("Δεν αγωνίστηκαν στον τελευταίο αγώνα: " + ", ".join(ab))
    st.markdown("**Τελευταίες μεταξύ τους αναμετρήσεις**")
    hh = bi.h2h(D, g["competition"], g["home_code"], g["away_code"])
    if hh.empty:
        st.write("Δεν βρέθηκαν πρόσφατες αναμετρήσεις στα δεδομένα.")
    else:
        st.dataframe(hh, hide_index=True)


def match_info_panel():
    st.subheader("ℹ️ Πληροφορίες αγώνα")
    st.caption("Για να καταλαβαίνεις τον αγώνα. Οι προτάσεις βασίζονται μόνο στη σύγκριση τιμών — όχι σε αυτά τα στοιχεία.")
    b = oa.board(D)
    if b.empty:
        st.write("Δεν υπάρχουν επερχόμενοι αγώνες.")
        return
    end = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    b = b[b["commence_time"] <= end].reset_index(drop=True)
    i = st.selectbox("Διάλεξε αγώνα", b.index, format_func=lambda k: f"{athens(b.at[k, 'commence_time'])} · "
                     f"{LEAGUE_NAME.get(b.at[k, 'fd_code'], '')} · {b.at[k, 'home_team']} - {b.at[k, 'away_team']}")
    r = b.loc[i]
    code = r["fd_code"]
    if code in rc.BASKET:
        basket_info_panel(r)
        return
    h, a = _fd_name(code, r["home_team"]), _fd_name(code, r["away_team"])
    if not (h and a):
        st.info("Για αυτή τη διοργάνωση ή αυτές τις ομάδες δεν υπάρχουν ακόμα αναλυτικά στατιστικά στο BETIQ (καλύπτονται: Super League, La Liga, Serie A, Premier League, Bundesliga, Ligue 1, EuroLeague).")
        return
    c = st.columns(2)
    for col, team, label, home in ((c[0], h, r["home_team"], True), (c[1], a, r["away_team"], False)):
        form, stats = _team_block(code, team, home)
        col.markdown(f"**{label}** ({'γηπεδούχος' if home else 'φιλοξενούμενη'})")
        if form is None:
            col.write("Χωρίς στοιχεία.")
            continue
        col.markdown("Τελευταίοι 5 αγώνες:<br>" + "<br>".join(form), unsafe_allow_html=True)
        col.dataframe(stats, hide_index=True)
    h2h = q("SELECT match_date, home_team, home_goals, away_goals, away_team FROM football_matches WHERE competition_code=? "
            "AND status='played' AND ((home_team=? AND away_team=?) OR (home_team=? AND away_team=?)) "
            "ORDER BY match_date DESC LIMIT 6", (code, h, a, a, h))
    st.markdown("**Τελευταίες μεταξύ τους αναμετρήσεις**")
    if h2h.empty:
        st.write("Δεν βρέθηκαν πρόσφατες αναμετρήσεις στα δεδομένα.")
    else:
        st.dataframe(pd.DataFrame({"Ημερομηνία": h2h["match_date"],
                                   "Αγώνας": h2h["home_team"] + " - " + h2h["away_team"],
                                   "Σκορ": [f"{int(x)}-{int(y)}" for x, y in zip(h2h["home_goals"], h2h["away_goals"])]}),
                     hide_index=True)


LEAGUE_NAME.update(rc.NAMES)


def _opp_table(d, cols):
    base = {"Πότε": d["commence_time"].map(athens), "Διοργάνωση": d["league"].map(rc.NAMES), "Αγώνας": d["match"],
            "Τι να παίξεις": d["label"]}
    base.update(cols)
    return pd.DataFrame(base)


def show_parlay(title, pl, stake):
    legs = pl["legs"]
    st.markdown(f"#### {title} — {len(legs)} επιλογές · συνολική απόδοση **{pl['odds']:.2f}**")
    c = st.columns(3)
    c[0].metric(f"Με €{stake:g} εισπράττεις", f"€{stake * pl['odds']:.2f}")
    c[1].metric("Πιθανότητα να πετύχει", f"{pl['p']:.1%}", f"περίπου 1 στις {1 / pl['p']:.0f} φορές", delta_color="off")
    c[2].metric("Κατά μέσο όρο κάθε φορά", f"€{stake * pl['ev']:+.2f}",
                help="Αν έπαιζες το ίδιο παρολί πολλές φορές, τόσο θα κέρδιζες (+) ή θα έχανες (−) κατά μέσο όρο κάθε φορά.")
    st.dataframe(_opp_table(legs, {"Απόδοση Stoiximan": legs["betano"].map(lambda x: f"{x:.2f}")}), hide_index=True)


def page_recs():
    st.title("🏠 Προτάσεις")
    st.write("Πρώτα οι **ευκαιρίες** — όταν ένας bookmaker «ξεχνιέται» και πληρώνει περισσότερο απ' όσο αξίζει. "
             "Από κάτω **προτάσεις για παρολί**. Σειρά: EuroLeague, Super League, Champions League, Europa League, "
             "Conference League, La Liga, Serie A, Premier League, Bundesliga, Ligue 1.")
    c = st.columns([1, 3])
    if c[0].button("🔄 Φέρε τις τελευταίες αποδόσεις"):
        if not os.getenv(oa.KEY_ENV):
            st.error("Λείπει το κλειδί του The Odds API.")
        else:
            with st.spinner("Λήψη τρεχουσών αποδόσεων…"):
                res = rc.refresh_all(D)
                rc.log_current(D)
            with st.expander("Τι ενημερώθηκε"):
                st.write("\n".join(f"- **{a}**: {b}" for a, b in res))
    rem = oa.remaining(D)
    c[1].caption(f"Πληρώνονται credits μόνο για διοργανώσεις με αγώνες τις επόμενες 3 ημέρες · απομένουν: {'—' if rem is None else rem}")
    df = rc.selections(D)
    if df.empty:
        st.info("Δεν υπάρχουν πρόσφατες αποδόσεις για τις επόμενες 3 ημέρες. Πάτα «Φέρε τις τελευταίες αποδόσεις».")
        return
    stx, nov, near = rc.opportunities(df)
    s = bk.get_settings(U)
    st.info(f"💶 Πόσα να ποντάρεις: έως **€{s['max_stake_pct'] * s['start_bankroll']:.2f}** σε κάθε μονό και έως "
            f"**€{s['daily_cap']:.2f}** συνολικά την ημέρα (και για τα παρολί). Αν δεν υπάρχει ευκαιρία, μην παίξεις μονό.")

    st.header("💎 Ευκαιρίες — ο bookmaker πληρώνει παραπάνω")
    st.subheader("🟢 Stoiximan — παίξ' το τώρα")
    if stx.empty:
        st.write("Καμία αυτή τη στιγμή.")
    else:
        st.dataframe(_opp_table(stx, {"Απόδοση που δίνει τώρα": stx["betano"].map(lambda x: f"{x:.2f}"),
                                      "Παίξ' το μόνο αν η Stoiximan δίνει τουλάχιστον": stx["need"].map(lambda x: f"{x:.2f}"),
                                      "Πόσο καλύτερη από τη σωστή τιμή": stx["edge_b"].map(lambda x: f"+{x:.1%}")}),
                     hide_index=True)
        st.caption("Οι αποδόσεις είναι της Betano (ίδια εταιρεία με τη Stoiximan) — επιβεβαίωσε στη Stoiximan πριν παίξεις.")
    st.subheader("🔵 Novibet — έλεγξε αυτά")
    if nov.empty:
        st.write("Καμία αυτή τη στιγμή.")
    else:
        st.dataframe(_opp_table(nov, {"Παίξ' το αν η Novibet δίνει τουλάχιστον": nov["need"].map(lambda x: f"{x:.2f}"),
                                      "Τόσο δίνει τώρα άλλη εταιρεία": [f"{o:.2f} ({b})" for o, b in zip(nov["best"], nov["best_book"])]}),
                     hide_index=True)
    st.subheader("👀 Κοντά σε ευκαιρία — έλεγξε στη Novibet")
    if near.empty:
        st.write("Τίποτα κοντά αυτή τη στιγμή.")
    else:
        st.dataframe(_opp_table(near, {"Παίξ' το αν η Novibet δίνει τουλάχιστον": near["need"].map(lambda x: f"{x:.2f}"),
                                       "Η καλύτερη απόδοση που βλέπουμε": near["top"].map(lambda x: f"{x:.2f}")}), hide_index=True)
        st.caption("Εδώ οι bookmakers πληρώνουν σχεδόν όσο αξίζει. Αν η Novibet δίνει τουλάχιστον τον αριθμό, γίνεται ευκαιρία.")

    st.header("🎯 Προτάσεις για παρολί")
    st.caption("Τα σκέλη διαλέγονται από τις επιλογές όπου η Stoiximan κρατάει τη μικρότερη προμήθεια (ένα ανά αγώνα, "
               "αποδόσεις 1.25–3.50). Κάθε σκέλος κουβαλάει την προμήθεια του bookmaker, γι' αυτό κατά μέσο όρο "
               "τα παρολί χάνουν λίγο — εκτός αν όλα τα σκέλη είναι ευκαιρίες. Τα νούμερα παρακάτω το δείχνουν ειλικρινά.")
    stake = st.number_input("Πόσα θες να παίξεις στο παρολί (€)", 1.0, 1000.0, 5.0, 1.0)
    cands = rc.parlay_candidates(df)
    if len(cands) < 2:
        st.write("Δεν υπάρχουν αρκετοί αγώνες με αποδόσεις Stoiximan αυτή τη στιγμή.")
    else:
        for key, title, target in rc.PROFILES:
            pl = rc.build_parlay(cands, target)
            if pl:
                show_parlay(title, pl, stake)
        st.subheader("🧮 Θέλω να εισπράξω…")
        want = st.number_input("Ποσό που θέλεις να εισπράξεις (€)", 10.0, 100000.0, 200.0, 10.0)
        pl = rc.build_parlay(cands, want / stake)
        if pl is None:
            st.warning(f"Με €{stake:g} θα χρειαζόσουν απόδοση {want / stake:.0f}, που δεν βγαίνει με τους τρέχοντες αγώνες.")
        else:
            show_parlay(f"Για €{want:g} με €{stake:g}", pl, stake)
        safe = rc.build_parlay(cands, 2.0)
        if safe:
            st.write(f"Με το πιο σίγουρο παρολί (απόδοση {safe['odds']:.2f}, πιθανότητα {safe['p']:.0%}), για να εισπράξεις "
                     f"€{want:g} θα έπρεπε να ποντάρεις **€{want / safe['odds']:.0f}**.")
            if want / safe["odds"] > s["daily_cap"]:
                st.warning(f"Αυτό ξεπερνά το ημερήσιο όριο των €{s['daily_cap']:.0f} που έχεις ορίσει.")
    st.divider()
    match_info_panel()


def page_track():
    st.title("📈 Πώς πάνε οι προτάσεις")
    st.write("Το BETIQ καταγράφει μόνο του κάθε πρόταση και το αποτέλεσμά της, ώστε να βλέπεις αν θα κέρδιζες.")
    rc.settle(D)
    sm, r, pl = rc.summary(D)
    groups = [("stoiximan", "🟢 Ευκαιρίες Stoiximan"), ("novibet", "🔵 Ευκαιρίες Novibet (αν έβρισκες την ελάχιστη απόδοση)")] + \
             [(k, f"Παρολί {t}") for k, t, _ in rc.PROFILES]
    for kind, title in groups:
        x = sm[kind]
        st.subheader(title)
        c = st.columns(4)
        c[0].metric("Πόσες προτάσεις έγιναν", x["total"], f"{x['settled']} έχουν τελειώσει", delta_color="off")
        c[1].metric("Κέρδος ή ζημιά αν έπαιζες €1 σε καθεμία", f"€{x['profit']:+.2f}")
        c[2].metric("Ποσοστό που κέρδισαν", pct(x["win"]))
        if kind in ("stoiximan", "novibet"):
            c[3].metric("Πόσο καλύτερες ήταν οι τιμές από τις τελικές", pct(x["clv"], True), f"σε {x['n_clv']}",
                        delta_color="off", help="Θετικό σημαίνει ότι οι προτάσεις πιάνουν καλύτερες τιμές από την αγορά λίγο πριν τον αγώνα.")
    st.caption("Για σοβαρό συμπέρασμα χρειάζονται περίπου 100 προτάσεις που έχουν τελειώσει. Μέχρι τότε η τύχη παίζει μεγάλο ρόλο.")
    if not r.empty:
        st.subheader("Τελευταίες ευκαιρίες")
        st.dataframe(pd.DataFrame({
            "Πότε": r["commence_time"].map(athens), "Πού": r["kind"].map({"stoiximan": "Stoiximan", "novibet": "Novibet"}),
            "Διοργάνωση": r["league"].map(rc.NAMES), "Αγώνας": r["match"], "Πρόταση": r["label"], "Απόδοση": r["odds"].map(ofmt),
            "Αποτέλεσμα": r["status"].map(lambda s: REC_STATUS.get(s, s)),
            "Κέρδος ή ζημιά με €1": [("—" if s == "open" else f"€{v - 1:+.2f}") for s, v in zip(r["status"], r["ret"].fillna(0))]}).head(100),
            hide_index=True)
    if not pl.empty:
        st.subheader("Τελευταία παρολί")
        names = {k: t for k, t, _ in rc.PROFILES}
        st.dataframe(pd.DataFrame({"Ημέρα": pl["first_seen"].str[:10], "Είδος": pl["profile"].map(names),
                                   "Επιλογές": pl["n_legs"], "Απόδοση": pl["odds"].map(ofmt),
                                   "Αποτέλεσμα": pl["status"].map(lambda s: REC_STATUS.get(s, s)),
                                   "Κέρδος ή ζημιά με €1": [("—" if s == "open" else f"€{v - 1:+.2f}") for s, v in zip(pl["status"], pl["ret"].fillna(0))]}),
                     hide_index=True)


import builder as bl


def page_builder():
    st.title("🧩 Φτιάξε το δικό σου παρολί")
    st.write("Πρόσθεσε όσες επιλογές θέλεις — ποδόσφαιρο, μπάσκετ, κόρνερ, κάρτες, σουτ, παίκτες. "
             "Το BETIQ υπολογίζει πόσο πιθανό είναι να πιάσει όλο μαζί.")
    legs = st.session_state.setdefault("legs", [])
    ev = bl.events(D)
    if ev.empty:
        st.info("Δεν υπάρχουν επερχόμενοι αγώνες. Πάτα «Φέρε τις τελευταίες αποδόσεις» στις Προτάσεις.")
        return
    st.subheader("1. Διάλεξε αγώνα")
    i = st.selectbox("Αγώνας", ev.index, format_func=lambda k: ev.at[k, "title"], label_visibility="collapsed")
    e = ev.loc[i].to_dict()
    st.subheader("2. Τι θέλεις να παίξεις")
    opts = bl.market_options(e)
    mk = st.selectbox("Αγορά", list(opts), format_func=opts.get, label_visibility="collapsed")
    k = bl.kind(mk)
    sel, line, pid, pname, stat = None, 0.0, None, None, None
    if k == "sel":
        ch = bl.choices(e, mk)
        sel = st.radio("Επιλογή", list(ch), format_func=ch.get, horizontal=True)
    elif k == "ou":
        ls = bl.lines(D, e, mk)
        c = st.columns(2)
        line = c[0].selectbox("Όριο", ls, index=len(ls) // 2, format_func=lambda x: f"{x:g}")
        sel = c[1].radio("Πάνω ή κάτω", ["O", "U"], format_func=lambda s: "Πάνω" if s == "O" else "Κάτω", horizontal=True)
    elif k == "hcp":
        ls = bl.lines(D, e, mk)
        line = st.selectbox("Handicap του γηπεδούχου", ls, index=len(ls) // 2, format_func=lambda x: f"{x:+g}")
        ch = {"H": f"{e['home']} με {line:+g}", "A": f"{e['away']} με {-line:+g}"}
        sel = st.radio("Επιλογή", list(ch), format_func=ch.get, horizontal=True)
    elif k == "cs":
        c = st.columns(2)
        sel = f"{int(c[0].number_input(f'Γκολ {e[chr(104)+chr(111)+chr(109)+chr(101)]}', 0, 9, 1))}-{int(c[1].number_input(f'Γκολ {e[chr(97)+chr(119)+chr(97)+chr(121)]}', 0, 9, 0))}"
    else:
        pl = bl.players(D, e)
        if pl.empty:
            st.warning("Δεν υπάρχουν προβλέψεις παικτών για αυτόν τον αγώνα.")
        else:
            j = st.selectbox("Παίκτης", pl.index, format_func=lambda x: f"{pl.at[x, 'player_name']} ({pl.at[x, 'team_code']})")
            pid, pname = pl.at[j, "player_id"], pl.at[j, "player_name"]
            stat = st.selectbox("Στατιστικό", list(bl.PROP_STATS), format_func=bl.PROP_STATS.get)
            ls = bl.prop_lines(D, e, pid, stat)
            c = st.columns(2)
            line = c[0].selectbox("Όριο", ls, index=len(ls) // 2, format_func=lambda x: f"{x:g}")
            sel = c[1].radio("Πάνω ή κάτω", ["O", "U"], format_func=lambda s: "Πάνω" if s == "O" else "Κάτω", horizontal=True)
    p = None
    if sel is not None:
        leg = dict(sport=e["sport"], key=e["key"], event_id=e["event_id"], code=e["code"], home=e["home"], away=e["away"],
                   match=e["match"], market=mk, sel=sel, line=float(line), player_id=pid, player_name=pname, stat=stat)
        leg["label"] = bl.label(leg)
        p, src = bl.leg_prob(D, leg)
        if p is None:
            st.warning(src)
        else:
            st.write(f"**{leg['label']}** — πιθανότητα **{p:.0%}**, σωστή απόδοση **{1 / p:.2f}** (πηγή: {src})")
    if st.button("➕ Πρόσθεσε στο παρολί", disabled=p is None or p <= 0):
        legs.append({**leg, "p": p, "src": src})
        st.rerun()

    st.subheader(f"3. Το παρολί σου — {len(legs)} επιλογές")
    if not legs:
        st.write("Πρόσθεσε επιλογές από πάνω.")
        return
    st.dataframe(pd.DataFrame({"Αγώνας": [l["match"] for l in legs], "Επιλογή": [l["label"] for l in legs],
                               "Πιθανότητα": [f"{l['p']:.0%}" for l in legs],
                               "Σωστή απόδοση": [f"{1 / l['p']:.2f}" for l in legs],
                               "Πηγή": [l["src"] for l in legs]}), hide_index=True)
    c = st.columns(2)
    rm = c[0].selectbox("Αφαίρεση επιλογής", range(len(legs)), format_func=lambda x: f"{x + 1}. {legs[x]['label']}")
    if c[0].button("➖ Αφαίρεσε"):
        legs.pop(rm)
        st.rerun()
    if c[1].button("🗑️ Άδειασε το παρολί"):
        legs.clear()
        st.rerun()
    res = bl.combine(D, legs)
    pr = res["p"]
    c = st.columns(3)
    c[0].metric("Πόσο πιθανό είναι να πιάσει", f"{pr:.1%}" if pr >= 0.001 else ("κάτω από 0.1%" if pr > 0 else "0%"),
                f"περίπου 1 στις {1 / pr:,.0f} φορές" if pr > 0 else "δεν μπορεί να πιάσει", delta_color="off")
    c[1].metric("Δυσκολία", res["difficulty"])
    c[2].metric("Σωστή απόδοση για όλο το παρολί", f"{1 / pr:,.2f}" if pr > 0 else "—",
                help="Η απόδοση που θα ήταν «δίκαιη» για αυτό το παρολί. Αν ο bookmaker δίνει λιγότερα, κατά μέσο όρο χάνεις.")
    for n in res["notes"]:
        st.warning(n)
    st.subheader("4. Τι δίνει ο bookmaker; (προαιρετικό)")
    c = st.columns(2)
    odds = c[0].number_input("Συνολική απόδοση του παρολί στη Novibet ή Stoiximan", 0.0, 1e7, 0.0, 0.5)
    stake = c[1].number_input("Πόσα θα παίξεις (€)", 0.5, 1000.0, 5.0, 0.5)
    if odds > 1 and pr > 0:
        evx = pr * odds - 1
        st.write(f"Αν πιάσει, εισπράττεις **€{stake * odds:,.2f}**.")
        if evx >= 0:
            st.success(f"Ο bookmaker δίνει περισσότερα απ' όσο αξίζει (+{evx:.1%}). Είναι σπάνιο — αξίζει.")
        else:
            st.info(f"Ο bookmaker δίνει λιγότερα απ' όσο αξίζει. Κατά μέσο όρο, κάθε φορά που το παίζεις "
                    f"χάνεις €{-stake * evx:.2f} ({evx:.0%}).")
    st.caption("Οι πιθανότητες για κόρνερ, κάρτες, σουτ και παίκτες βγαίνουν από μοντέλα του BETIQ που δεν έχουν "
               "συγκριθεί με την αγορά — είναι λογικές εκτιμήσεις, όχι εγγυημένες.")


CSS = """<style>
div[data-testid="stButton"] button {width: 100%; border-radius: 10px; padding: 0.35rem 0.3rem; font-weight: 600;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
</style>"""


def _short(r):
    if r["market"] in ("1X2", "ML"):
        return {"H": "1", "D": "Χ", "A": "2"}[r["sel"]]
    return f"{'Over' if r['sel'] == 'O' else 'Under'} {r['line']:g}"


def _leg_from_row(r):
    basket = r["league"] in rc.BASKET
    h, a = r["match"].split(" - ", 1)
    return dict(sport="basketball" if basket else "football", key=f"{'O' if basket else 'F'}|{r['event_id']}",
                event_id=r["event_id"], code=r["league"], home=h, away=a, match=r["match"],
                market=("TOT" if basket else "OU") if r["market"] == "OU" else r["market"], sel=r["sel"],
                line=float(r["line"]), player_id=None, player_name=None, stat=None, label=r["label"],
                p=float(r["p"]), src="τιμή αγοράς (Pinnacle)")


def _buttons(container, rows, good, close, eid):
    if rows.empty:
        container.caption("—")
        return
    cols = container.columns(len(rows))
    for col, (idx, r) in zip(cols, rows.iterrows()):
        tag = "🟢 " if idx in good else ("🟡 " if idx in close else "")
        if col.button(f"{tag}{_short(r)} · {r['need']:.2f}", key=f"bt_{eid}_{r['market']}_{r['sel']}_{r['line']}",
                      type="primary" if idx in good else "secondary",
                      help=f"{r['label']} — σωστή απόδοση {r['fair']:.2f}. Αξίζει αν η Novibet/Stoiximan δίνει ≥ {r['need']:.2f}"):
            legs = st.session_state.setdefault("legs", [])
            leg = _leg_from_row(r)
            if any(l["key"] == leg["key"] and l["market"] == leg["market"] and l["sel"] == leg["sel"] and l["line"] == leg["line"] for l in legs):
                st.session_state["toast"] = "Είναι ήδη στο κουπόνι"
            else:
                legs.append(leg)
                st.session_state["toast"] = f"Μπήκε στο κουπόνι: {r['label']}"
            st.rerun()


def coupon_sidebar():
    st.markdown(CSS, unsafe_allow_html=True)
    if st.session_state.get("toast"):
        st.toast(st.session_state.pop("toast"))
    legs = st.session_state.setdefault("legs", [])
    st.sidebar.markdown(f"### 🧾 Κουπόνι ({len(legs)})")
    if not legs:
        st.sidebar.caption("Πάτα μια απόδοση στους «Αγώνες» για να μπει εδώ.")
        return
    for i, l in enumerate(legs):
        st.sidebar.markdown(f"{i + 1}. **{l['label']}**  \n<span style='color:#888'>{l['match']}</span>", unsafe_allow_html=True)
    res = bl.combine(D, legs)
    p = res["p"]
    st.sidebar.metric("Πιθανότητα να πιάσει", f"{p:.1%}" if p >= 0.001 else ("κάτω από 0.1%" if p > 0 else "0%"),
                      res["difficulty"], delta_color="off")
    st.sidebar.markdown(f"Σωστή συνολική απόδοση: **{1 / p:,.2f}**  \nΠερίπου 1 στις {1 / p:,.0f} φορές" if p > 0
                        else "Αυτός ο συνδυασμός δεν μπορεί να πιάσει.")
    for n in res["notes"]:
        st.sidebar.caption("⚠️ " + n)
    if st.sidebar.button("🗑️ Άδειασε το κουπόνι"):
        legs.clear()
        st.rerun()


def page_board():
    st.title("⚽🏀 Αγώνες")
    st.markdown("Πάνω σε κάθε κουμπί είναι η **ελάχιστη απόδοση** που πρέπει να δίνει η **Novibet** ή η **Stoiximan** "
                "για να αξίζει η επιλογή. Σύγκρινε νούμερο με νούμερο. 🟢 = κάποιος bookmaker τη δίνει ήδη (ευκαιρία) · "
                "🟡 = κοντά. **Πάτα ένα κουμπί** για να μπει στο 🧾 κουπόνι (αριστερά).")
    df = rc.selections(D)
    if df.empty:
        st.info("Δεν υπάρχουν πρόσφατες αποδόσεις. Πήγαινε στο «🎯 Τι να παίξω σήμερα» και πάτα «Φέρε τις τελευταίες αποδόσεις».")
        return
    stx, nov, near = rc.opportunities(df)
    good, close = set(stx.index) | set(nov.index), set(near.index)
    comps = [c for c in rc.COMPS if c in set(df["league"])]
    for tab, code in zip(st.tabs([rc.NAMES[c] for c in comps]), comps):
        with tab:
            d = df[df["league"] == code]
            hc = st.columns([2.2, 3, 4.6])
            hc[1].caption("Τελικό αποτέλεσμα" if code not in rc.BASKET else "Νικητής (με παράταση)")
            hc[2].caption("Γκολ Over / Under" if code not in rc.BASKET else "Σύνολο πόντων Over / Under")
            for eid in d["event_id"].unique():
                g = d[d["event_id"] == eid]
                r0 = g.iloc[0]
                h, a = r0["match"].split(" - ", 1)
                with st.container(border=True):
                    c = st.columns([2.2, 3, 4.6])
                    c[0].markdown(f"**{h}**  \n**{a}**  \n<span style='color:#888'>{athens(r0['commence_time'])}</span>",
                                  unsafe_allow_html=True)
                    _buttons(c[1], g[g["market"].isin(["1X2", "ML"])], good, close, eid)
                    ou = g[g["market"] == "OU"]
                    if code not in rc.BASKET:
                        ou = ou[ou["line"].isin([2.5, 3.5])]
                    _buttons(c[2], ou, good, close, eid)


def _pick_card(r, where, edge, cheap=False):
    with st.container(border=True):
        c = st.columns([3, 2])
        c[0].markdown(f"**{'👉 Παίξε: ' if not cheap else ''}{r['label']}**  \n{r['match']}  \n"
                      f"<span style='color:#888'>{rc.NAMES.get(r['league'], r['league'])} · {athens(r['commence_time'])}</span>",
                      unsafe_allow_html=True)
        if where == "stoiximan" and not cheap:
            c[1].markdown(f"🟢 **Stoiximan** δίνει **{r['betano']:.2f}** (σωστή {r['fair']:.2f}, +{edge:.1%})  \n"
                          f"Παίξ' το αν δίνει **τουλάχιστον {r['need']:.2f}**")
        else:
            bp = r["best"] if pd.notna(r["best"]) else r["betano"]
            c[1].markdown(f"🔵 **Novibet**: παίξ' το αν δίνει **τουλάχιστον {r['need']:.2f}**  \n"
                          f"Σωστή απόδοση {r['fair']:.2f} · η καλύτερη αλλού {bp:.2f} ({edge:+.1%})")


def page_today():
    st.title("🎯 Τι να παίξω σήμερα")
    c = st.columns([1, 3])
    if c[0].button("🔄 Φέρε τις τελευταίες αποδόσεις"):
        if not os.getenv(oa.KEY_ENV):
            st.error("Λείπει το κλειδί του The Odds API.")
        else:
            with st.spinner("Λήψη τρεχουσών αποδόσεων…"):
                rc.refresh_all(D)
                rc.log_current(D)
    rem = oa.remaining(D)
    c[1].caption(f"Δωρεάν μονάδες αποδόσεων που απομένουν αυτόν τον μήνα: {'—' if rem is None else rem}")
    df = rc.selections(D)
    if df.empty:
        st.info("Δεν υπάρχουν πρόσφατες αποδόσεις. Πάτα «Φέρε τις τελευταίες αποδόσεις».")
        return
    stx, nov, near = rc.opportunities(df)
    s = bk.get_settings(U)
    unit = s["max_stake_pct"] * s["start_bankroll"]
    picks = sorted([(r["edge_b"], "stoiximan", r) for _, r in stx.iterrows()] +
                   [(r["edge_best"], "novibet", r) for _, r in nov.iterrows()], key=lambda x: -x[0])
    if picks:
        st.success(f"✅ Βρέθηκαν {len(picks)} ευκαιρίες. Πόσα να παίξεις: **€{unit:.2f}** στην καθεμία, "
                   f"έως **€{s['daily_cap']:.0f}** συνολικά σήμερα.")
        for edge, where, r in picks[:6]:
            _pick_card(r, where, edge)
    else:
        st.warning("**Σήμερα δεν υπάρχει πραγματική ευκαιρία.** Η καθαρή πρόταση: **μην παίξεις μονό στοίχημα.**")
        cheap = df[df["fair"] <= ve.MAX_ODDS].copy()
        cheap["bestp"] = cheap[["betano", "best"]].max(axis=1)
        cheap["edge"] = cheap["bestp"] * cheap["p"] - 1
        cheap = cheap.dropna(subset=["edge"]).sort_values("edge", ascending=False).head(3)
        if not cheap.empty:
            st.write("Αν θες οπωσδήποτε να παίξεις, αυτές είναι οι επιλογές που **χάνουν το λιγότερο** κατά μέσο όρο "
                     "— και γίνονται ευκαιρία αν η Novibet δίνει τουλάχιστον όσο γράφει:")
            for _, r in cheap.iterrows():
                _pick_card(r, "novibet", r["edge"], cheap=True)
    st.divider()
    st.subheader("🎯 Παρολί της ημέρας")
    cands = rc.parlay_candidates(df)
    if len(cands) < 2:
        st.write("Δεν υπάρχουν αρκετοί αγώνες με αποδόσεις Stoiximan αυτή τη στιγμή.")
        return
    stake = st.number_input("Πόσα θες να παίξεις στο παρολί (€)", 1.0, 1000.0, 5.0, 1.0, key="today_stake")
    for key, title, target in rc.PROFILES:
        pl = rc.build_parlay(cands, target)
        if pl:
            show_parlay(title, pl, stake)


@st.cache_data(ttl=600, show_spinner="Υπολογισμός προβλέψεων…")
def _pred_cards():
    import predictions as pr
    return pr.cards(storage.connect(), 3)


def page_predictions():
    import predictions as pr
    st.title("🔮 Προβλέψεις")
    st.write("Για κάθε αγώνα: πιθανότερο αποτέλεσμα, γκολ, Goal-Goal, κόρνερ, κάρτες και πιθανότερο σκορ, με την πιθανότητα δίπλα.")
    st.warning("**«Πιθανό» δεν σημαίνει «αξίζει».** Μια πρόβλεψη 80% πληρώνει συνήθως κάτω από 1.25 — αν ο bookmaker "
               "δίνει λιγότερο από τη σωστή απόδοση, κατά μέσο όρο χάνεις. Για ευκαιρίες δες το «🎯 Τι να παίξω σήμερα».")
    cs = _pred_cards()
    if not cs:
        st.info("Δεν υπάρχουν επερχόμενοι αγώνες. Πάτα «Φέρε τις τελευταίες αποδόσεις» στο «🎯 Τι να παίξω σήμερα».")
        return
    try:
        pr.log(D, cs)
    except Exception:
        pass
    when = st.radio("Πότε", ["Σήμερα", "Αύριο", "Επόμενες 3 ημέρες"], horizontal=True)
    today = pd.Timestamp.now(tz="Europe/Athens").date()
    day = lambda c: pd.Timestamp(c["sort"]).tz_convert("Europe/Athens").date()
    if when == "Σήμερα":
        cs = [c for c in cs if day(c) == today]
    elif when == "Αύριο":
        cs = [c for c in cs if day(c) == today + timedelta(days=1)]

    st.subheader("⭐ Οι πιο σίγουρες προβλέψεις")
    tp = pr.top(cs)
    if not tp:
        st.write("Καμία πρόβλεψη πάνω από 70% γι' αυτό το διάστημα.")
    else:
        comp = lambda c: rc.NAMES.get(c, config.EL_COMPETITIONS.get(c, c))
        st.dataframe(pd.DataFrame({"Πότε": [athens(p["when"]) for p in tp], "Διοργάνωση": [comp(p["code"]) for p in tp],
                                   "Αγώνας": [p["match"] for p in tp], "Πρόβλεψη": [p["label"] for p in tp],
                                   "Πιθανότητα": [f"{p['p']:.0%}" for p in tp],
                                   "Σωστή απόδοση": [f"{1 / p['p']:.2f}" for p in tp],
                                   "Πηγή": [p["src"] for p in tp]}), hide_index=True)
        pick = st.multiselect("Πρόσθεσε στο κουπόνι", range(len(tp)),
                              format_func=lambda k: f"{tp[k]['label']} — {tp[k]['match']} ({tp[k]['p']:.0%})")
        if st.button("➕ Στο κουπόνι", disabled=not pick):
            legs = st.session_state.setdefault("legs", [])
            for k in pick:
                p = dict(tp[k])
                if p["sport"] == "basketball" and p["market"] == "TOT":
                    p["market"] = "TOT"
                p.update(player_id=None, player_name=None, stat=None)
                if not any(l["key"] == p["key"] and l["market"] == p["market"] and l["sel"] == p["sel"] and l["line"] == p["line"] for l in legs):
                    legs.append(p)
            st.session_state["toast"] = "Μπήκαν στο κουπόνι"
            st.rerun()

    st.subheader("Όλοι οι αγώνες")
    groups = {}
    for c in cs:
        groups.setdefault(c["code"], []).append(c)
    order = sorted(groups, key=lambda c: (0 if c == "E" else rc.POP.get(c, 50)))
    for code in order:
        g = groups[code]
        st.markdown(f"**{rc.NAMES.get(code, config.EL_COMPETITIONS.get(code, code))}**")
        st.dataframe(pd.DataFrame([{"Πότε": athens(c["sort"]), "Αγώνας": c["match"], **c["cols"]} for c in g]).fillna("—"),
                     hide_index=True)

    st.subheader("📊 Πόσο πετυχαίνουν οι προβλέψεις")
    try:
        pr.settle(D)
    except Exception:
        pass
    for days in (7, 30):
        s = pr.summary(D, days)
        st.markdown(f"**Τελευταίες {days} ημέρες**")
        if s.empty:
            st.caption("Δεν υπάρχουν ακόμα αποτελέσματα. Οι προβλέψεις καταγράφονται αυτόματα και ελέγχονται μετά τον αγώνα.")
        else:
            st.dataframe(s, hide_index=True)
    st.caption("«Πέτυχαν» = πόσες βγήκαν σωστές. «Αναμενόταν» = ο μέσος όρος των πιθανοτήτων που δώσαμε· αν τα δύο είναι "
               "κοντά, οι πιθανότητες είναι σωστές. Το ποσοστό επιτυχίας ΔΕΝ είναι κέρδος — δες την τελευταία στήλη.")


PAGES = {"1. Σύνοψη ημέρας": page_daily, "2. Ανάλυση ποδοσφαίρου": page_football,
         "3. Ανάλυση μπάσκετ": page_basketball, "4. Στατιστικά παικτών μπάσκετ": page_props, "5. Έλεγχος απόδοσης": page_value,
         "6. Παρολί από καταχωρημένες αποδόσεις": page_combo, "7. Ταμείο & στοιχήματα": page_bankroll,
         "8. Πόσο αξιόπιστα είναι τα μοντέλα": page_perf, "9. Πηγές δεδομένων": page_data}
SIMPLE = {"🎯 Τι να παίξω σήμερα": page_today, "⚽🏀 Αγώνες": page_board, "🔮 Προβλέψεις": page_predictions, "🧩 Περισσότερες επιλογές (κόρνερ, κάρτες, παίκτες…)": page_builder, "📋 Όλες οι προτάσεις αναλυτικά": page_recs, "📈 Πώς πάνε οι προτάσεις": page_track}
st.sidebar.title("BETIQ")
adv = st.sidebar.toggle("Εργαλεία για προχωρημένους (με τεχνικούς όρους)")
if adv:
    with st.sidebar.expander("📖 Τι σημαίνουν οι όροι"):
        st.markdown(GLOSSARY)
PAGES = {**SIMPLE, **(PAGES if adv else {})}
page = st.sidebar.radio("Μενού", list(PAGES))
st.sidebar.caption("Στατιστική πληροφόρηση — όχι υπόσχεση κέρδους. Η εφαρμογή δεν τοποθετεί στοιχήματα.")
coupon_sidebar()
PAGES[page]()
