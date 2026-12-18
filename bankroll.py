"""BETIQ — bankroll, ποντάρισμα, καταγραφή/εκκαθάριση στοιχημάτων, CLV. Πραγματικά και paper χωριστά.

Κανόνες: ¼ Kelly με τη ΣΥΝΤΗΡΗΤΙΚΗ πιθανότητα · έως 2% του τρέχοντος bankroll ανά στοίχημα ·
ημερήσιο ανώτατο όριο (όριο, όχι υποχρέωση) · πραγματικό stake προτείνεται μόνο για «Strong Value» ·
το stake υπολογίζεται από το ΤΡΕΧΟΝ bankroll: μετά από ζημιές μικραίνει — ποτέ κυνήγι ζημιών.
"""
from __future__ import annotations

import io
import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import value_engine as ve

TZ = ZoneInfo("Europe/Athens")
DEFAULTS = {"start_bankroll": 50.0, "daily_cap": 5.0, "max_stake_pct": 0.02, "kelly_fraction": 0.25, "min_stake": 0.5}
LIMITS = {"start_bankroll": (1, 1e6), "daily_cap": (0, 1e6), "max_stake_pct": (0.001, 0.05),
          "kelly_fraction": (0.01, 0.5), "min_stake": (0.1, 100)}
PROP_COLS = {"PTS": ["pts"], "REB": ["reb"], "AST": ["ast"], "PR": ["pts", "reb"], "PA": ["pts", "ast"],
             "RA": ["reb", "ast"], "PRA": ["pts", "reb", "ast"], "3PM": ["fg3m"], "STL": ["stl"], "BLK": ["blk"]}
BET_FIELDS = ["entry_id", "sport", "event_id", "event_label", "event_date", "competition", "market", "selection",
              "line", "player_id", "player_name", "bookmaker", "model", "model_prob", "ev", "value_class", "note",
              "combo_legs"]
ID_COL = {"odds_entries": "entry_id", "bets": "bet_id"}
SIGNATURE = {"odds_entries": ["entered_at", "event_id", "market", "selection", "line", "odds", "player_id"],
             "bets": ["created_at", "kind", "event_id", "market", "selection", "line", "odds", "stake"]}
TEXT_COLS = {"event_id": str, "player_id": str, "selection": str, "created_at": str, "entered_at": str,
             "settled_at": str, "combo_legs": str}


def now_local():
    return datetime.now(TZ)


def _num(x, default=0.0):
    try:
        x = float(x)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _is_combo(r):
    v = r.get("combo_legs")
    return isinstance(v, str) and v.strip() != ""


def get_settings(uconn):
    s = dict(DEFAULTS)
    for k, v in ve._q(uconn, "SELECT key, value FROM bankroll_settings").itertuples(index=False):
        try:
            s[k] = float(v)
        except ValueError:
            pass
    return s


def set_setting(uconn, key, value):
    if key not in LIMITS:
        raise ValueError(f"Άγνωστη ρύθμιση {key}.")
    lo, hi = LIMITS[key]
    value = float(value)
    if not lo <= value <= hi:
        raise ValueError(f"Η ρύθμιση {key} πρέπει να είναι μεταξύ {lo} και {hi}.")
    with uconn:
        uconn.execute("INSERT OR REPLACE INTO bankroll_settings (key, value) VALUES (?, ?)", (key, str(value)))


def state(uconn, kind="real"):
    s = get_settings(uconn)
    b = ve._q(uconn, "SELECT * FROM bets WHERE kind=?", (kind,))
    pl = open_st = exposure = 0.0
    if not b.empty:
        st = b[b["status"] != "open"]
        pl = float((st["return_amount"].fillna(0) - st["stake"]).sum())
        open_st = float(b.loc[b["status"] == "open", "stake"].sum())
        exposure = float(b.loc[b["created_at"].astype(str).str.startswith(now_local().date().isoformat()), "stake"].sum())
    bank = s["start_bankroll"] + pl
    return dict(settings=s, start=s["start_bankroll"], pl=pl, bankroll=bank, open_stakes=open_st,
                available=bank - open_st, today_exposure=exposure,
                remaining_today=max(0.0, s["daily_cap"] - exposure))


def suggest_stake(p_cons, push, odds, st, value_class="Strong Value"):
    s = st["settings"]
    if value_class != "Strong Value":
        return 0.0, "Όχι πραγματικό ποντάρισμα: η πηγή δεν έχει επαληθευτεί ακόμα με CLV. Συνιστάται paper bet."
    if p_cons is None or not np.isfinite(p_cons) or odds <= 1:
        return 0.0, "Δεν υπάρχει συντηρητική πιθανότητα — αποχή."
    f = (1 - push) * (p_cons * odds - 1) / (odds - 1)
    if f <= 0:
        return 0.0, "Η συντηρητική εκτίμηση δεν δίνει θετικό EV — αποχή."
    cap = min(s["max_stake_pct"] * st["bankroll"], st["remaining_today"], st["available"])
    stake = math.floor(max(0.0, min(f * s["kelly_fraction"] * st["bankroll"], cap)) * 10) / 10
    if stake < s["min_stake"]:
        return 0.0, "Κάτω από το ελάχιστο ποντάρισμα ή εξαντλημένο ημερήσιο όριο — αποχή."
    return stake, (f"{s['kelly_fraction']:.0%} Kelly με συντηρητική πιθανότητα · έως {s['max_stake_pct']:.0%} "
                   f"του bankroll · ημερήσιο όριο €{s['daily_cap']:.2f}")


def place_bet(uconn, kind, odds, stake, **f):
    if kind not in ("real", "paper"):
        raise ValueError("Το είδος είναι real ή paper.")
    odds, stake = float(odds), round(float(stake), 2)
    if odds <= 1 or stake <= 0:
        raise ValueError("Μη έγκυρη απόδοση ή ποσό.")
    if kind == "real":
        st = state(uconn, "real")
        if stake > st["remaining_today"] + 1e-9:
            raise ValueError(f"Ξεπερνά το ημερήσιο όριο (διαθέσιμο σήμερα €{st['remaining_today']:.2f}).")
        if stake > st["available"] + 1e-9:
            raise ValueError("Ξεπερνά το διαθέσιμο bankroll.")
    cols = ["created_at", "kind", "odds", "stake", "status"] + BET_FIELDS
    vals = [now_local().isoformat(timespec="seconds"), kind, odds, stake, "open"] + [f.get(c) for c in BET_FIELDS]
    with uconn:
        cur = uconn.execute(f"INSERT INTO bets ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
    return cur.lastrowid


def _ou(value, line, sel, odds):
    if abs(value - line) < 1e-9:
        return 1.0
    return odds if (value > line) == (sel == "O") else 0.0


def _hcp(diff, line, odds):
    parts = [line - 0.25, line + 0.25] if round(abs(line) * 4) % 2 == 1 else [line]
    r = 0.0
    for p in parts:
        adj = diff + p
        r += (odds if adj > 1e-9 else 1.0 if abs(adj) <= 1e-9 else 0.0) / len(parts)
    return r


def leg_return(leg, dconn):
    """Επιστροφή ανά μονάδα πονταρίσματος (0 / 0.5 / 1 / απόδοση …) ή None αν δεν υπάρχει ακόμα αποτέλεσμα."""
    sport, mk, s = leg.get("sport"), leg.get("market"), str(leg.get("selection"))
    L, o = _num(leg.get("line")), float(leg["odds"])
    if sport == "football":
        m = ve._q(dconn, "SELECT status, home_goals, away_goals, ht_home_goals, ht_away_goals FROM football_matches "
                         "WHERE match_id=?", (ve._fd_match_id(dconn, leg["event_id"]),))
        if m.empty or m["status"].iloc[0] != "played":
            return None
        r = m.iloc[0]
        hg, ag = (r["ht_home_goals"], r["ht_away_goals"]) if str(mk).startswith("HT_") else (r["home_goals"], r["away_goals"])
        if pd.isna(hg) or pd.isna(ag):
            return None
        res = "H" if hg > ag else "D" if hg == ag else "A"
        if mk in ("1X2", "HT_1X2"):
            return o if s == res else 0.0
        if mk == "DC":
            return o if res in {"1X": "HD", "12": "HA", "X2": "DA"}.get(s, "") else 0.0
        if mk == "DNB":
            return 1.0 if res == "D" else (o if s == res else 0.0)
        if mk in ("OU", "HT_OU"):
            return _ou(hg + ag, L, s, o)
        if mk == "TEAM_H":
            return _ou(hg, L, s, o)
        if mk == "TEAM_A":
            return _ou(ag, L, s, o)
        if mk == "BTTS":
            return o if ((hg > 0 and ag > 0) == (s == "Y")) else 0.0
        if mk == "AH":
            return _hcp(hg - ag if s == "H" else ag - hg, L, o)
        if mk == "CS":
            return o if s == f"{int(hg)}-{int(ag)}" else 0.0
        return None
    g = ve._q(dconn, "SELECT played, home_score, away_score FROM basket_games WHERE game_id=?", (leg["event_id"],))
    if g.empty or int(g["played"].iloc[0]) != 1:
        return None
    hs, as_ = float(g["home_score"].iloc[0]), float(g["away_score"].iloc[0])
    if sport == "basketball":
        if mk == "ML":
            return o if (hs > as_) == (s == "H") else 0.0
        if mk == "HCP":
            return _hcp(hs - as_ if s == "H" else as_ - hs, L, o)
        if mk == "TOT":
            return _ou(hs + as_, L, s, o)
        if mk == "TT_H":
            return _ou(hs, L, s, o)
        if mk == "TT_A":
            return _ou(as_, L, s, o)
        return None
    b = ve._q(dconn, "SELECT minutes, pts, reb, ast, fg3m, stl, blk FROM basket_player_box "
                     "WHERE game_id=? AND player_id=?", (leg["event_id"], leg.get("player_id")))
    if b.empty or not _num(b["minutes"].iloc[0]) > 0:
        return 1.0          # δεν αγωνίστηκε → void
    v = sum(_num(b[c].iloc[0]) for c in PROP_COLS.get(mk, []))
    return _ou(v, L, s, o)


def closing_clv(b, dconn):
    """CLV = απόδοση × πιθανότητα closing (χωρίς γκανιότα) − 1. Betfair closing, αλλιώς Pinnacle closing.
    Μόνο για 1Χ2, Over/Under 2.5 και κύρια γραμμή Asian Handicap."""
    if b.get("sport") != "football" or _is_combo(b):
        return None
    o = ve._q(dconn, "SELECT * FROM football_odds_hist WHERE match_id=?", (ve._fd_match_id(dconn, b["event_id"]),))
    if o.empty:
        return None
    r = o.iloc[0]
    mk, s, L = b.get("market"), str(b.get("selection")), _num(b.get("line"))

    def pick(bf, ps):
        for cols in (bf, ps):
            v = [ve._f(r.get(c)) for c in cols]
            if all(np.isfinite(v)):
                return v
        return None

    if mk == "1X2":
        odds, sels = pick(["bfec_h", "bfec_d", "bfec_a"], ["psc_h", "psc_d", "psc_a"]), "HDA"
    elif mk == "OU" and abs(L - 2.5) < 1e-9:
        odds, sels = pick(["bfec_o25", "bfec_u25"], ["psc_o25", "psc_u25"]), "OU"
    elif mk == "AH":
        hl = ve._f(r.get("ahc_line"))
        if np.isnan(hl) or not ((s == "H" and abs(L - hl) < 1e-9) or (s == "A" and abs(L + hl) < 1e-9)):
            return None
        odds, sels = pick(["bfec_ahh", "bfec_aha"], ["psc_ahh", "psc_aha"]), "HA"
    else:
        return None
    if odds is None or s not in sels:
        return None
    p = ve.devig_power(odds)
    return None if p is None else float(b["odds"]) * float(p[sels.index(s)]) - 1


def settle_open(uconn, dconn):
    b = ve._q(uconn, "SELECT * FROM bets WHERE status='open'")
    n = 0
    for r in b.to_dict("records"):
        if _is_combo(r):
            rets = [leg_return(l, dconn) for l in json.loads(r["combo_legs"])]
            if any(x == 0.0 for x in rets if x is not None):
                ret = 0.0
            elif any(x is None for x in rets):
                continue
            else:
                ret = float(np.prod(rets))
        else:
            ret = leg_return(r, dconn)
            if ret is None:
                continue
        if ret == 0:
            status = "lost"
        elif abs(ret - 1) < 1e-9:
            status = "void"
        elif ret < 1:
            status = "half_lost"
        elif not _is_combo(r) and ret < float(r["odds"]) - 1e-9:
            status = "half_won"
        else:
            status = "won"
        with uconn:
            uconn.execute("UPDATE bets SET status=?, return_amount=?, settled_at=?, clv=? WHERE bet_id=?",
                          (status, round(float(r["stake"]) * ret, 2), now_local().isoformat(timespec="seconds"),
                           closing_clv(r, dconn), int(r["bet_id"])))
        n += 1
    return n


def update_clv(uconn, dconn):
    """Συμπληρώνει CLV όταν οι closing αποδόσεις δημοσιεύτηκαν μετά την εκκαθάριση."""
    b = ve._q(uconn, "SELECT * FROM bets WHERE status!='open' AND clv IS NULL AND sport='football'")
    n = 0
    for r in b.to_dict("records"):
        c = closing_clv(r, dconn)
        if c is not None:
            with uconn:
                uconn.execute("UPDATE bets SET clv=? WHERE bet_id=?", (c, int(r["bet_id"])))
            n += 1
    return n


def set_result(uconn, bet_id, status):
    r = ve._q(uconn, "SELECT stake, odds FROM bets WHERE bet_id=?", (int(bet_id),))
    if r.empty:
        raise ValueError("Δεν βρέθηκε το στοίχημα.")
    stake, odds = float(r["stake"].iloc[0]), float(r["odds"].iloc[0])
    mult = {"won": odds, "lost": 0.0, "void": 1.0, "half_won": (odds + 1) / 2, "half_lost": 0.5}[status]
    with uconn:
        uconn.execute("UPDATE bets SET status=?, return_amount=?, settled_at=? WHERE bet_id=?",
                      (status, round(stake * mult, 2), now_local().isoformat(timespec="seconds"), int(bet_id)))


def max_drawdown(start, pl_seq):
    path = np.r_[start, start + np.cumsum(np.asarray(pl_seq, float))]
    peak = np.maximum.accumulate(path)
    dd = peak - path
    pct = dd / np.where(peak > 0, peak, np.nan)
    return float(dd.max()), float(np.nanmax(pct)) if np.isfinite(pct).any() else 0.0


def stats(uconn, kind="real"):
    s = get_settings(uconn)
    b = ve._q(uconn, "SELECT * FROM bets WHERE kind=?", (kind,))
    out = dict(bets=len(b), open=0, settled=0, staked=0.0, pl=0.0, yield_=np.nan, roi=np.nan, win_pct=np.nan,
               max_dd=0.0, max_dd_pct=0.0, avg_odds=np.nan, avg_clv=np.nan, n_clv=0)
    empty_eq = pd.DataFrame(columns=["settled_at", "bankroll"])
    if b.empty:
        return out, empty_eq
    out["open"] = int((b["status"] == "open").sum())
    st = b[b["status"] != "open"].sort_values("settled_at")
    if st.empty:
        return out, empty_eq
    pl = st["return_amount"].fillna(0) - st["stake"]
    staked = float(st["stake"].sum())
    decided = st[st["status"] != "void"]
    dd, ddp = max_drawdown(s["start_bankroll"], pl.to_numpy())
    clv = st["clv"].dropna()
    out.update(settled=len(st), staked=staked, pl=float(pl.sum()), yield_=float(pl.sum() / staked) if staked else np.nan,
               roi=float(pl.sum() / s["start_bankroll"]),
               win_pct=float(decided["status"].isin(["won", "half_won"]).mean()) if len(decided) else np.nan,
               max_dd=dd, max_dd_pct=ddp, avg_odds=float(st["odds"].mean()),
               avg_clv=float(clv.mean()) if len(clv) else np.nan, n_clv=len(clv))
    equity = pd.DataFrame({"settled_at": st["settled_at"].to_numpy(),
                           "bankroll": s["start_bankroll"] + pl.cumsum().to_numpy()})
    return out, equity


def breakdown(uconn, kind, by):
    b = ve._q(uconn, "SELECT * FROM bets WHERE kind=? AND status!='open'", (kind,))
    if b.empty:
        return pd.DataFrame()
    b["pl"] = b["return_amount"].fillna(0) - b["stake"]
    g = b.groupby(b[by].fillna("—")).agg(στοιχήματα=("bet_id", "count"), ποντάρισμα=("stake", "sum"),
                                         P_L=("pl", "sum"), μέσο_CLV=("clv", "mean"))
    g["yield"] = g["P_L"] / g["ποντάρισμα"]
    return g.round(3)


def export_csv(uconn, table):
    return ve._q(uconn, f"SELECT * FROM {table}").to_csv(index=False).encode("utf-8-sig")


def import_csv(uconn, table, data):
    new = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", dtype=TEXT_COLS)
    tcols = [r[1] for r in uconn.execute(f"PRAGMA table_info({table})")]
    new = new[[c for c in tcols if c != ID_COL[table] and c in new.columns]]
    old = ve._q(uconn, f"SELECT * FROM {table}")
    sig = [c for c in SIGNATURE[table] if c in new.columns]
    if not old.empty and sig:
        key = lambda d: d[sig].astype(str).agg("|".join, axis=1)
        new = new[~key(new).isin(set(key(old)))]
    if new.empty:
        return 0
    new.to_sql(table, uconn, if_exists="append", index=False)
    uconn.commit()
    return len(new)
