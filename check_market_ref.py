import pandas as pd
import data_collector as d
import storage

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
c = storage.connect()
d.collect_fd_fixtures(c, d.HttpClient())
print(storage.read_sql(c, "SELECT scope, status, message FROM ingestion_log WHERE scope LIKE 'fixtures/%' "
                          "ORDER BY run_id DESC LIMIT 2").to_string(index=False))
print(storage.read_sql(c, "SELECT m.match_date, m.competition_code AS comp, m.home_team, m.away_team, r.snapshot_at, "
                          "r.ps_h, r.ps_d, r.ps_a, r.ps_o25, r.ps_u25, r.ah_line FROM football_market_ref r "
                          "JOIN football_matches m USING (match_id) ORDER BY m.match_date LIMIT 15").to_string(index=False))
