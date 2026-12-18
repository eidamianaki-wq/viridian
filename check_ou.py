import storage
import recommend as rc

lam = rc.lam_from_main(2.5, 0.5)
print(f"Γραμμή 2.5 με 50%: αναμενόμενα γκολ {lam:.2f} · P(Over 2.5)={rc._p_over_eff(lam, 2.5):.3f} · P(Over 3.5)={1 - rc._pois.cdf(3, lam):.3f}")
lam = rc.lam_from_main(3.25, 0.5)
print(f"Γραμμή 3.25 με 50%: αναμενόμενα γκολ {lam:.2f} · P(Over 2.5)={1 - rc._pois.cdf(2, lam):.3f} · P(Over 3.5)={1 - rc._pois.cdf(3, lam):.3f}")
df = rc.selections(storage.connect())
ou = df[(df["market"] == "OU") & (df["league"] != "EL")]
print(f"\nΕπιλογές συνολικά: {len(df)} · Over/Under ποδοσφαίρου: {len(ou)} σε γραμμές {sorted(ou['line'].unique())}")
x = df[df["match"].str.contains("Frosinone|Lecce|Bayern Munich", regex=True) & (df["league"] != "EL")]
print(x[["match", "label", "fair", "need"]].round(2).to_string(index=False))
