import pandas as pd
import storage
import basket_info as bi
import value_engine as ve

pd.set_option("display.width", 250)
conn = storage.connect()
print("Νέες συνδέσεις EuroLeague:", bi.link_all(conn))
ev = ve._q(conn, "SELECT e.event_id, e.home_team, e.away_team, g.home_team AS el_home, g.away_team AS el_away "
                 "FROM oa_events e LEFT JOIN basket_games g ON g.game_id = e.fd_match_id WHERE e.fd_code='EL'")
print(ev[["home_team", "away_team", "el_home", "el_away"]].to_string(index=False))
row = ve._q(conn, "SELECT g.* FROM oa_events e JOIN basket_games g ON g.game_id = e.fd_match_id WHERE e.fd_code='EL' LIMIT 1")
if not row.empty:
    g = row.iloc[0]
    s = bi.team_summary(conn, g["competition"], int(g["season"]), g["home_code"])
    print(f"\n{g['home_team']}: {s['w']}-{s['l']}\n" + "\n".join(s["form"]) + "\n" + s["table"].to_string(index=False))
    print(bi.top_players(conn, g["competition"], int(g["season"]), g["home_code"]).to_string(index=False))
    print("Απουσίες:", bi.absences(conn, g["competition"], int(g["season"]), g["home_code"]))
