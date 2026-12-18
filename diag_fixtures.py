import pandas as pd
import config
import data_cleaning as dc
from data_collector import HttpClient

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 14)
h = HttpClient()
for path in ("fixtures.csv", "new_league_fixtures.csv"):
    raw, origin = h.get(f"{config.FD_BASE}/{path}", 0)
    df, bad = dc.read_fd_csv(raw)
    print(f"\n{path}: {origin}, γραμμές={len(df)}, χαλασμένες={bad}")
    print("στήλες:", list(df.columns))
    if not df.empty:
        key = "Div" if "Div" in df.columns else ("Country" if "Country" in df.columns else df.columns[0])
        print(df[key].value_counts().head(25).to_string())
        print(df.iloc[:6, :12].to_string())
