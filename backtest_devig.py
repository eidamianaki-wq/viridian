"""BETIQ — Στάδιο 4Ε: μέθοδοι αφαίρεσης γκανιότας και όρια αποδόσεων.
bet365 ως εγγύτερος διαθέσιμος δείκτης για Novibet. Pinnacle pre-closing = δίκαιη τιμή τη στιγμή του στοιχήματος,
Pinnacle closing = μέτρο σύγκρισης (CLV). Ίδια μέθοδος αφαίρεσης γκανιότας και για τα δύο.
"""
import numpy as np
import pandas as pd

import config
import data_cleaning as dc
from data_collector import HttpClient

LEAGUES = ["E0", "D1", "SP1", "I1", "F1", "G1"]
SEASONS = ["2223", "2324", "2425", "2526", "2627"]
METHODS = ["αναλογική", "power", "shin"]
CAPS = [None, 5.0, 3.0]
THRESHOLDS = [0.0, 0.02, 0.04]
MARKETS = {
    "1X2": dict(pre=["PSH", "PSD", "PSA"], close=["PSCH", "PSCD", "PSCA"], book=["B365H", "B365D", "B365A"]),
    "OU2.5": dict(pre=["P>2.5", "P<2.5"], close=["PC>2.5", "PC<2.5"], book=["B365>2.5", "B365<2.5"]),
}


def devig(Q, method):
    """Q: πίνακας n×k με 1/απόδοση. Επιστρέφει πιθανότητες που αθροίζουν σε 1."""
    if method == "αναλογική":
        return Q / Q.sum(1, keepdims=True)
    if method == "power":
        k = np.ones(len(Q))
        for _ in range(60):
            Qk = Q ** k[:, None]
            f = Qk.sum(1) - 1
            fp = (Qk * np.log(Q)).sum(1)
            k = k - f / fp
        return Q ** k[:, None]
    S = Q.sum(1, keepdims=True)
    lo, hi = np.zeros(len(Q)), np.full(len(Q), 0.4)

    def p_of(z):
        z = z[:, None]
        return (np.sqrt(z ** 2 + 4 * (1 - z) * Q ** 2 / S) - z) / (2 * (1 - z))

    for _ in range(60):
        mid = (lo + hi) / 2
        over = p_of(mid).sum(1) > 1
        lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
    P = p_of((lo + hi) / 2)
    return P / P.sum(1, keepdims=True)


def load_all():
    http, frames = HttpClient(), []
    for lg in LEAGUES:
        for se in SEASONS:
            try:
                raw, _ = http.get(f"{config.FD_BASE}/mmz4281/{se}/{lg}.csv", 1e9)
            except Exception:
                continue
            df, _ = dc.read_fd_csv(raw)
            if not df.empty:
                frames.append(df.assign(σεζόν=se, πρωτ=lg))
    return pd.concat(frames, ignore_index=True, sort=False)


def outcomes(d, market):
    hg, ag = pd.to_numeric(d["FTHG"], errors="coerce"), pd.to_numeric(d["FTAG"], errors="coerce")
    if market == "1X2":
        return np.stack([hg > ag, hg == ag, hg < ag], 1).astype(float)
    return np.stack([hg + ag > 2.5, hg + ag < 2.5], 1).astype(float)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    df = load_all()
    acc, bets, seas = [], [], []
    for mk, sp in MARKETS.items():
        cols = sp["pre"] + sp["close"] + sp["book"]
        if not all(c in df.columns for c in cols):
            continue
        d = df[cols + ["FTHG", "FTAG", "σεζόν"]].copy()
        for c in cols + ["FTHG", "FTAG"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna()
        d = d[(d[cols] > 1).all(axis=1)]
        Y = outcomes(d, mk)
        Qpre, Qcl = 1 / d[sp["pre"]].to_numpy(), 1 / d[sp["close"]].to_numpy()
        B = d[sp["book"]].to_numpy()
        S = np.repeat(d["σεζόν"].to_numpy()[:, None], B.shape[1], 1).ravel()
        for m in METHODS:
            Ppre, Pcl = devig(Qpre, m), devig(Qcl, m)
            acc.append({"αγορά": mk, "μέθοδος": m, "αγώνες": len(d),
                        "LL_closing": -np.log(np.clip((Pcl * Y).sum(1), 1e-12, None)).mean(),
                        "LL_pre": -np.log(np.clip((Ppre * Y).sum(1), 1e-12, None)).mean(),
                        "Brier_closing": ((Pcl - Y) ** 2).sum(1).mean()})
            E, C = (B * Ppre - 1).ravel(), (B * Pcl - 1).ravel()
            P, O = np.where(Y == 1, B - 1, -1.0).ravel(), B.ravel()
            for cap in CAPS:
                mc = np.ones_like(O, bool) if cap is None else O <= cap
                for thr in THRESHOLDS:
                    sel = mc & (E > thr)
                    n = int(sel.sum())
                    if n < 2:
                        continue
                    roi = P[sel].mean()
                    se = P[sel].std(ddof=1) / np.sqrt(n)
                    bets.append({"αγορά": mk, "μέθοδος": m, "max_απόδοση": cap or "-", "κατώφλι": thr,
                                 "στοιχήματα": n, "ROI": roi, "z_ROI": roi / se, "μέσο_CLV": C[sel].mean(),
                                 "%θετ_CLV": (C[sel] > 0).mean(), "μέση_απόδοση": O[sel].mean()})
                    if cap == 5.0 and thr == 0.02:
                        for s in np.unique(S[sel]):
                            ms = sel & (S == s)
                            seas.append({"αγορά": mk, "μέθοδος": m, "σεζόν": s, "στοιχήματα": int(ms.sum()),
                                         "ROI": P[ms].mean(), "μέσο_CLV": C[ms].mean()})
    print("=== Ακρίβεια Pinnacle ανά μέθοδο αφαίρεσης γκανιότας (μικρότερο = καλύτερο) ===")
    print(pd.DataFrame(acc).round(5).to_string(index=False))
    print("\n=== bet365: στοίχημα όταν απόδοση × δίκαιη_πιθανότητα − 1 > κατώφλι ===")
    print("(z_ROI: |z|<2 = δεν ξεχωρίζει από την τύχη)")
    print(pd.DataFrame(bets).round(4).to_string(index=False))
    print("\n=== Σταθερότητα ανά σεζόν (max απόδοση 5, κατώφλι 2%) ===")
    print(pd.DataFrame(seas).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
