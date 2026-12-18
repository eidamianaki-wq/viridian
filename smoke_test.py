import os
import sys
import tempfile

os.environ["BETIQ_DB"] = os.path.join(tempfile.mkdtemp(), "smoke.db")

import logging
import config
import data_collector as dcol
import storage


def main():
    logging.basicConfig(level=logging.WARNING)
    conn, http = storage.connect(), dcol.HttpClient()
    dcol.collect_fd_main(conn, http, seasons=["2526", config.FD_CURRENT_SEASON], leagues=["E0", "G1"])
    dcol.collect_fd_extra(conn, http, leagues=["AUT"])
    dcol.collect_fd_fixtures(conn, http)
    dcol.collect_clubelo(conn, http)
    dcol.collect_el_schedule(conn, http, "E", config.EL_CURRENT_SEASON)
    dcol.collect_el_boxscores(conn, "E", config.EL_CURRENT_SEASON, max_games=3)
    fq, bq = dcol.refresh_quality(conn)

    log = storage.read_sql(conn, "SELECT source_id, scope, status, rows_fetched, rows_written, message "
                                 "FROM ingestion_log ORDER BY run_id")
    print("=== INGESTION LOG ===\n" + log.to_string(max_colwidth=120))
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in
              ["football_matches", "football_odds_hist", "club_elo", "basket_games",
               "basket_player_box", "basket_team_games"]}
    print("\n=== ROWS ===", counts)
    print("\n=== QUALITY FOOTBALL ===\n" + fq.to_string())
    print("\n=== QUALITY BASKETBALL ===\n" + bq.to_string())
    print("\n=== SAMPLE BOX ===\n" + storage.read_sql(conn, "SELECT * FROM basket_player_box LIMIT 5").to_string())

    checks = {
        "football results loaded": counts["football_matches"] > 300,
        "closing odds loaded": counts["football_odds_hist"] > 300,
        "clubelo loaded (or reported unavailable)": counts["club_elo"] > 100 or log.loc[log["source_id"] == "clubelo", "status"].eq("unavailable").any(),
        "euroleague schedule loaded": counts["basket_games"] > 100,
        "euroleague box scores loaded": counts["basket_player_box"] > 20,
        "team games derived": counts["basket_team_games"] >= 2,
        "no errors in log": not log["status"].eq("error").any(),
    }
    print("\n=== CHECKS ===")
    for k, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
