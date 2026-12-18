"""BETIQ — Στάδιο 4Δ: «value απέναντι στην αγορά».
Pinnacle pre-closing χωρίς γκανιότα = εκτίμηση πραγματικής πιθανότητας. Value όταν ένας bookmaker
δίνει μεγαλύτερη απόδοση από τη δίκαιη. Όλες οι pre-closing αποδόσεις είναι της ίδιας χρονικής στιγμής.
Αξιολόγηση: ROI και CLV έναντι Pinnacle closing (χωρίς γκανιότα).
"""
import numpy as np
import pandas as pd

import config
import data_cleaning as dc
from data_collector import HttpClient

LEAGUES = ["E0", "D1", "SP1", "I1", "F1", "G1"]
SEASONS = ["2223", "2324", "2425", "2526", "2627"]
THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.05]
BOOKS = {"bet365": "B365", "μέση_αγοράς": "Avg", "καλύτερη_αγοράς": "Max"}


def _num(df, cols):
    return df[cols].apply(pd.to_numeric, errors="coerce")


def _novig(df, cols):
    inv = 1 / _num(df, cols)
    return inv.div(inv.sum(axis=1), axis=0)


def selections(df, league, season):
    out = []
    goals_h = pd.to_numeric(df.get("FTHG"), errors="coerce")
    goals_a = pd.to_numeric(df.get("FTAG"), errors="coerce")
    res = np.where(goals_h > goals_a, "H", np.where(goals_h < goals_a, "A", "D"))
    tot = goals_h + goals_a
    if all(c in df for c in ["PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA"]):
        fair, close = _novig(df, ["PSH", "PSD", "PSA"]), _novig(df, ["PSCH", "PSCD", "PSCA"])
        for i, s in enumerate("HDA"):
            for book, pre in BOOKS.items():
                if f"{pre}{s}" in df:
                    out.append(pd.DataFrame({"αγορά": "1X2", "βιβλίο": book, "πρωτ": league, "σεζόν": season,
                                             "odds": pd.to_numeric(df[f"{pre}{s}"], errors="coerce"),
                                             "p_fair": fair.iloc[:, i].to_numpy(), "p_close": close.iloc[:, i].to_numpy(),
                                             "win": (res == s).astype(float)}))
    if all(c in df for c in ["P>2.5", "P<2.5", "PC>2.5", "PC<2.5"]):
        fair, close = _novig(df, ["P>2.5", "P<2.5"]), _novig(df, ["PC>2.5", "PC<2.5"])
        for i, (s, sym) in enumerate((("O", ">"), ("U", "<"))):
            for book, pre in BOOKS.items():
                if f"{pre}{sym}2.5" in df:
                    win = (tot > 2.5) if s == "O" else (tot < 2.5)
                    out.append(pd.DataFrame({"αγορά": "OU2.5", "βιβλίο": book, "πρωτ": league, "σεζόν": season,
                                             "odds": pd.to_numeric(df[f"{pre}{sym}2.5"], errors="coerce"),
                                             "p_fair": fair.iloc[:, i].to_numpy(), "p_close": close.iloc[:, i].to_numpy(),
                                             "win": win.astype(float).to_numpy()}))
    return out


def summarize(S, thr):
    d = S[S["edge"] > thr]
    rows = []
    for (m, b), g in d.groupby(["αγορά", "βιβλίο"]):
        n = len(g)
        roi = g["profit"].mean()
        se = g["profit"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({"αγορά": m, "βιβλίο": b, "κατώφλι": thr, "στοιχήματα": n, "ROI": roi, "z_ROI": roi / se,
                     "μέσο_CLV": g["clv"].mean(), "%_θετικό_CLV": (g["clv"] > 0).mean(),
                     "μέση_απόδοση": g["odds"].mean()})
    return rows


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    http, parts = HttpClient(), []
    for lg in LEAGUES:
        for se in SEASONS:
            try:
                raw, _ = http.get(f"{config.FD_BASE}/mmz4281/{se}/{lg}.csv", 1e9)
            except Exception as e:
                print(f"{lg}/{se}: {e}")
                continue
            df, _ = dc.read_fd_csv(raw)
            if not df.empty:
                parts += selections(df, lg, se)
    S = pd.concat(parts, ignore_index=True).dropna()
    S = S[(S["odds"] > 1) & (S["p_fair"] > 0) & (S["p_close"] > 0)]
    S["edge"] = S["odds"] * S["p_fair"] - 1
    S["clv"] = S["odds"] * S["p_close"] - 1
    S["profit"] = np.where(S["win"] == 1, S["odds"] - 1, -1.0)
    print(f"Επιλογές συνολικά: {len(S)} από {S.groupby(['πρωτ','σεζόν']).ngroups} πρωταθλήματα-σεζόν")

    base = S.groupby(["αγορά", "βιβλίο"]).agg(στοιχήματα=("profit", "size"), ROI=("profit", "mean"),
                                               μέσο_CLV=("clv", "mean"))
    print("\n=== Αναφορά: ΟΛΕΣ οι επιλογές χωρίς φίλτρο (κόστος γκανιότας) ===\n" + base.round(4).to_string())

    rows = []
    for thr in THRESHOLDS:
        rows += summarize(S, thr)
    print("\n=== Στοίχημα όταν απόδοση × πιθανότητα_Pinnacle − 1 > κατώφλι ===")
    print("(z_ROI: |z|<2 = δεν ξεχωρίζει από την τύχη · CLV έναντι Pinnacle closing)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    for book in ("bet365", "καλύτερη_αγοράς"):
        d = S[(S["edge"] > 0.02) & (S["βιβλίο"] == book)]
        if d.empty:
            continue
        t = d.groupby(["αγορά", "σεζόν"]).agg(στοιχήματα=("profit", "size"), ROI=("profit", "mean"),
                                              μέσο_CLV=("clv", "mean"))
        print(f"\n=== Σταθερότητα ανά σεζόν: {book}, κατώφλι 2% ===\n" + t.round(4).to_string())


if __name__ == "__main__":
    main()
