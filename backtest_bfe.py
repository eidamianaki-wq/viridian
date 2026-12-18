"""BETIQ — Στάδιο 4ΣΤ: Betfair Exchange ως τιμή αναφοράς (το football-data.co.uk δεν δίνει πλέον Pinnacle)."""
import numpy as np
import pandas as pd

from backtest_devig import devig, load_all, outcomes


def coverage(df):
    rows = []
    for (lg, se), g in df.groupby(["πρωτ", "σεζόν"]):
        def pct(c):
            return round(100 * pd.to_numeric(g[c], errors="coerce").notna().mean(), 1) if c in g.columns else 0.0
        rows.append({"πρωτ": lg, "σεζόν": se, "αγώνες": len(g), "%PSH": pct("PSH"), "%PSCH": pct("PSCH"),
                     "%BFEH": pct("BFEH"), "%BFECH": pct("BFECH"), "%BFE>2.5": pct("BFE>2.5"),
                     "%BFEAHH": pct("BFEAHH"), "%B365H": pct("B365H")})
    return pd.DataFrame(rows)


def accuracy(df):
    specs = {
        "1X2": {"Pinnacle closing": ["PSCH", "PSCD", "PSCA"], "Betfair closing": ["BFECH", "BFECD", "BFECA"],
                "Μέση closing": ["AvgCH", "AvgCD", "AvgCA"], "Pinnacle pre": ["PSH", "PSD", "PSA"],
                "Betfair pre": ["BFEH", "BFED", "BFEA"], "bet365 pre": ["B365H", "B365D", "B365A"]},
        "OU2.5": {"Pinnacle closing": ["PC>2.5", "PC<2.5"], "Betfair closing": ["BFEC>2.5", "BFEC<2.5"],
                  "Μέση closing": ["AvgC>2.5", "AvgC<2.5"], "Pinnacle pre": ["P>2.5", "P<2.5"],
                  "Betfair pre": ["BFE>2.5", "BFE<2.5"], "bet365 pre": ["B365>2.5", "B365<2.5"]}}
    rows = []
    for mk, srcs in specs.items():
        cols = [c for v in srcs.values() for c in v]
        if not all(c in df.columns for c in cols):
            continue
        d = df[cols + ["FTHG", "FTAG"]].apply(pd.to_numeric, errors="coerce").dropna()
        d = d[(d[cols] > 1).all(axis=1)]
        if d.empty:
            continue
        Y = outcomes(d, mk)
        for name, cs in srcs.items():
            P = devig(1 / d[cs].to_numpy(), "power")
            rows.append({"αγορά": mk, "πηγή": name, "κοινοί_αγώνες": len(d),
                         "LogLoss": -np.log(np.clip((P * Y).sum(1), 1e-12, None)).mean(),
                         "Brier": ((P - Y) ** 2).sum(1).mean(),
                         "μέση_γκανιότα": float(((1 / d[cs]).sum(1) - 1).mean())})
    return pd.DataFrame(rows)


def value_test(df):
    specs = {"1X2": dict(ref=["BFEH", "BFED", "BFEA"], close=["BFECH", "BFECD", "BFECA"],
                         pclose=["PSCH", "PSCD", "PSCA"], book=["B365H", "B365D", "B365A"]),
             "OU2.5": dict(ref=["BFE>2.5", "BFE<2.5"], close=["BFEC>2.5", "BFEC<2.5"],
                           pclose=["PC>2.5", "PC<2.5"], book=["B365>2.5", "B365<2.5"])}
    rows, seas = [], []
    for mk, sp in specs.items():
        cols = sp["ref"] + sp["close"] + sp["book"]
        if not all(c in df.columns for c in cols):
            continue
        pcols = [c for c in sp["pclose"] if c in df.columns]
        d = df[cols + pcols + ["FTHG", "FTAG", "σεζόν"]].copy()
        for c in cols + pcols + ["FTHG", "FTAG"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=cols + ["FTHG", "FTAG"])
        d = d[(d[cols] > 1).all(axis=1)]
        if d.empty:
            continue
        Y, B = outcomes(d, mk), d[sp["book"]].to_numpy()
        Pref = devig(1 / d[sp["ref"]].to_numpy(), "power")
        Pcl = devig(1 / d[sp["close"]].to_numpy(), "power")
        Ppin = np.full_like(Pcl, np.nan)
        if len(pcols) == len(sp["pclose"]):
            pc = d[sp["pclose"]].to_numpy()
            ok = np.all(pc > 1, axis=1)
            if ok.any():
                Ppin[ok] = devig(1 / pc[ok], "power")
        S = np.repeat(d["σεζόν"].to_numpy()[:, None], B.shape[1], 1).ravel()
        E, C, Cp = (B * Pref - 1).ravel(), (B * Pcl - 1).ravel(), (B * Ppin - 1).ravel()
        P, O = np.where(Y == 1, B - 1, -1.0).ravel(), B.ravel()
        for cap in (None, 5.0):
            mc = np.ones_like(O, bool) if cap is None else O <= cap
            for thr in (0.0, 0.02, 0.04):
                sel = mc & (E > thr)
                n = int(sel.sum())
                if n < 2:
                    continue
                roi = P[sel].mean()
                se = P[sel].std(ddof=1) / np.sqrt(n)
                cp = Cp[sel][np.isfinite(Cp[sel])]
                rows.append({"αγορά": mk, "max_απόδοση": cap or "-", "κατώφλι": thr, "στοιχήματα": n, "ROI": roi,
                             "z_ROI": roi / se, "CLV_vs_Betfair": C[sel].mean(), "%θετ_CLV_BF": (C[sel] > 0).mean(),
                             "CLV_vs_Pinnacle": cp.mean() if len(cp) else np.nan, "n_με_Pinnacle": len(cp),
                             "μέση_απόδοση": O[sel].mean()})
                if cap == 5.0 and thr == 0.02:
                    for s in np.unique(S[sel]):
                        ms = sel & (S == s)
                        seas.append({"αγορά": mk, "σεζόν": s, "στοιχήματα": int(ms.sum()), "ROI": P[ms].mean(),
                                     "CLV_vs_Betfair": C[ms].mean()})
    return pd.DataFrame(rows), pd.DataFrame(seas)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    df = load_all()
    print("=== Διαθεσιμότητα πηγών ανά πρωτάθλημα/σεζόν (% αγώνων με τιμή) ===")
    print(coverage(df).to_string(index=False))
    print("\n=== Ακρίβεια πηγών στους ΙΔΙΟΥΣ αγώνες (power de-vig · μικρότερο = καλύτερο) ===")
    print(accuracy(df).round(5).to_string(index=False))
    bets, seas = value_test(df)
    print("\n=== bet365 έναντι δίκαιης τιμής Betfair (pre-closing, ίδια στιγμή) ===")
    print("(z_ROI: |z|<2 = δεν ξεχωρίζει από την τύχη)")
    print(bets.round(4).to_string(index=False))
    print("\n=== Σταθερότητα ανά σεζόν (max απόδοση 5, κατώφλι 2%) ===")
    print(seas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
