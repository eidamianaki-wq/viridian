"""BETIQ — αυτόματη συλλογή από δωρεάν, νόμιμα προσβάσιμες πηγές."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import time
from datetime import date
from urllib.parse import urlparse

import pandas as pd
import requests

import config
import data_cleaning as dc
import storage

log = logging.getLogger("betiq.collector")


class HttpClient:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT
        self._last = {}
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _throttle(self, host):
        delay = config.HOST_DELAY_S.get(host, config.POLITE_DELAY_S)
        wait = delay - (time.monotonic() - self._last.get(host, -1e9))
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()

    def get(self, url, max_age_h, headers=None):
        key = hashlib.sha1(url.encode()).hexdigest()
        body_p, meta_p = config.CACHE_DIR / f"{key}.bin", config.CACHE_DIR / f"{key}.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        if body_p.exists() and time.time() - meta.get("fetched_at", 0) < max_age_h * 3600:
            return body_p.read_bytes(), "cache"
        h = dict(headers or {})
        if body_p.exists():
            if meta.get("etag"):
                h["If-None-Match"] = meta["etag"]
            if meta.get("last_modified"):
                h["If-Modified-Since"] = meta["last_modified"]
        host, resp = urlparse(url).netloc, None
        for attempt in range(3):
            self._throttle(host)
            try:
                resp = self.session.get(url, headers=h, timeout=config.HTTP_TIMEOUT)
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(15 * (attempt + 1))
                continue
            break
        if resp.status_code == 304 and body_p.exists():
            meta["fetched_at"] = time.time()
            meta_p.write_text(json.dumps(meta))
            return body_p.read_bytes(), "not_modified"
        resp.raise_for_status()
        body_p.write_bytes(resp.content)
        meta_p.write_text(json.dumps({"url": url, "fetched_at": time.time(),
                                      "etag": resp.headers.get("ETag"),
                                      "last_modified": resp.headers.get("Last-Modified")}))
        return resp.content, "network"


def _get_any(http, urls, max_age_h):
    last = None
    for u in urls:
        try:
            return http.get(u, max_age_h)
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
    raise last


def _job(conn, source_id, scope, fn):
    run_id = storage.start_run(conn, source_id, scope)
    try:
        res = fn() or {}
        status = res.pop("status", "ok")
        storage.finish_run(conn, run_id, status, **res)
        log.info("%-10s %-22s %s %s", source_id, scope, status, res.get("message", ""))
        return True
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else None
        status = "not_available" if code == 404 else "error"
        storage.finish_run(conn, run_id, status, message=f"HTTP {code}: {e}"[:500])
        log.warning("%s %s -> %s (HTTP %s)", source_id, scope, status, code)
    except (requests.ConnectionError, requests.Timeout) as e:
        storage.finish_run(conn, run_id, "unavailable", message=f"Η πηγή δεν απαντά: {type(e).__name__}"[:500])
        log.warning("%s %s -> η πηγή δεν απαντά (%s)", source_id, scope, type(e).__name__)
    except Exception as e:
        storage.finish_run(conn, run_id, "error", message=f"{type(e).__name__}: {e}"[:500])
        log.exception("%s %s απέτυχε", source_id, scope)
    return False


def _result(fetched, written, new, origin, bad, rep):
    return dict(rows_fetched=fetched, rows_written=written, rows_new=new,
                message=f"{origin}; bad_lines={bad}; " + ", ".join(f"{k}={v}" for k, v in rep.items()))


def collect_fd_main(conn, http, seasons=None, leagues=None):
    for season in seasons or config.FD_SEASONS:
        age = config.CURRENT_MAX_AGE_H if season == config.FD_CURRENT_SEASON else config.PAST_MAX_AGE_H
        for code in leagues or list(config.FD_MAIN_LEAGUES):
            def fn(url=f"{config.FD_BASE}/mmz4281/{season}/{code}.csv", code=code, season=season, age=age):
                raw, origin = http.get(url, age)
                df, bad = dc.read_fd_csv(raw)
                matches, odds, rep = dc.clean_fd_main(df, code, season, storage.utcnow())
                new = storage.upsert(conn, "football_matches", matches, ["match_id"])
                storage.upsert(conn, "football_odds_hist", odds, ["match_id"])
                return _result(len(df), len(matches), new, origin, bad, rep)
            _job(conn, "fd_couk", f"{code}/{season}", fn)


def collect_fd_extra(conn, http, leagues=None):
    for code in leagues or list(config.FD_EXTRA_LEAGUES):
        def fn(url=f"{config.FD_BASE}/new/{code}.csv", code=code):
            raw, origin = http.get(url, config.CURRENT_MAX_AGE_H)
            df, bad = dc.read_fd_csv(raw)
            matches, odds, rep = dc.clean_fd_extra(df, code, storage.utcnow())
            new = storage.upsert(conn, "football_matches", matches, ["match_id"])
            storage.upsert(conn, "football_odds_hist", odds, ["match_id"])
            return _result(len(df), len(matches), new, origin, bad, rep)
        _job(conn, "fd_couk", f"new/{code}", fn)


MARKET_REF_DDL = """CREATE TABLE IF NOT EXISTS football_market_ref (
    match_id TEXT NOT NULL, snapshot_at TEXT NOT NULL,
    ps_h REAL, ps_d REAL, ps_a REAL, ps_o25 REAL, ps_u25 REAL, ah_line REAL, ps_ahh REAL, ps_aha REAL,
    b365_h REAL, b365_d REAL, b365_a REAL, avg_h REAL, avg_d REAL, avg_a REAL, max_h REAL, max_d REAL, max_a REAL,
    PRIMARY KEY (match_id, snapshot_at))"""


def _snapshot_time(url):
    """Χρόνος δημοσίευσης του αρχείου (Last-Modified), αλλιώς ο χρόνος λήψης."""
    import email.utils
    from datetime import timezone
    p = config.CACHE_DIR / f"{hashlib.sha1(url.encode()).hexdigest()}.json"
    try:
        lm = json.loads(p.read_text()).get("last_modified")
        if lm:
            return email.utils.parsedate_to_datetime(lm).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    return storage.utcnow()


def collect_fd_fixtures(conn, http):
    with conn:
        conn.execute(MARKET_REF_DDL)
    for kind, path in (("main", "fixtures.csv"), ("extra", "new_league_fixtures.csv")):
        def fn(kind=kind, path=path):
            url = f"{config.FD_BASE}/{path}"
            raw, origin = http.get(url, 3)
            df, bad = dc.read_fd_csv(raw)
            fx, rep = dc.clean_fd_fixtures(df, kind, storage.utcnow())
            new = storage.upsert(conn, "football_matches", fx, ["match_id"],
                                 update_where="football_matches.status = 'scheduled'")
            n_ref = 0
            if kind == "main":
                ref = dc.fixture_market_ref(df, _snapshot_time(url))
                n_ref = storage.upsert(conn, "football_market_ref", ref, ["match_id", "snapshot_at"])
            res = _result(len(df), len(fx), new, origin, bad, rep)
            res["message"] += f"; market_ref_new={n_ref}"
            return res
        _job(conn, "fd_couk", f"fixtures/{kind}", fn)


def collect_clubelo(conn, http, day=None):
    day = day or date.today().isoformat()

    def fn():
        raw, origin = _get_any(http, [f"https://api.clubelo.com/{day}", f"http://api.clubelo.com/{day}"], 20)
        df = pd.read_csv(io.BytesIO(raw))
        dc._require(df, ["Club", "Country", "Level", "Elo"])
        out = pd.DataFrame({
            "snapshot_date": day, "club": df["Club"].astype(str).str.strip(), "country": df["Country"],
            "level": pd.to_numeric(df["Level"], errors="coerce"),
            "elo": pd.to_numeric(df["Elo"], errors="coerce"),
            "rank": pd.to_numeric(df["Rank"], errors="coerce") if "Rank" in df else float("nan"),
        })
        out = out[out["elo"].between(500, 2500)].drop_duplicates(["snapshot_date", "club"])
        new = storage.upsert(conn, "club_elo", out, ["snapshot_date", "club"])
        return dict(rows_fetched=len(df), rows_written=len(out), rows_new=new, message=origin)
    _job(conn, "clubelo", day, fn)


def collect_fdorg(conn, http):
    key = os.getenv(config.FDORG_KEY_ENV)
    if not key:
        storage.finish_run(conn, storage.start_run(conn, "fd_org", "all"), "skipped",
                           message="Χωρίς FOOTBALL_DATA_ORG_KEY — προαιρετική πηγή")
        return
    for api_code in config.FDORG_COMPETITIONS:
        def fn(api_code=api_code):
            raw, origin = http.get(f"{config.FDORG_BASE}/competitions/{api_code}/matches", 6,
                                   headers={"X-Auth-Token": key})
            matches = dc.clean_fdorg(json.loads(raw), api_code, storage.utcnow())
            new = storage.upsert(conn, "football_matches", matches, ["match_id"])
            return dict(rows_fetched=len(matches), rows_written=len(matches), rows_new=new, message=origin)
        _job(conn, "fd_org", api_code, fn)


def collect_el_schedule(conn, http, comp, season):
    age = config.CURRENT_MAX_AGE_H if season == config.EL_CURRENT_SEASON else config.PAST_MAX_AGE_H

    def fn():
        raw, origin = http.get(f"{config.EL_API_V2}/competitions/{comp}/seasons/{comp}{season}/games", age)
        payload = json.loads(raw)
        items = payload.get("data", payload) if isinstance(payload, dict) else payload
        games = dc.clean_el_games(pd.json_normalize(items), comp, season, storage.utcnow())
        new = storage.upsert(conn, "basket_games", games, ["game_id"])
        return dict(rows_fetched=len(items), rows_written=len(games), rows_new=new,
                    message=f"{origin}; played={int(games['played'].sum())}; "
                            f"qc={int(games['qc_flags'].ne('').sum())}")
    _job(conn, "euroleague", f"{comp}{season}/games", fn)


def collect_el_boxscores(conn, comp, season, max_games=None):
    def fn():
        try:
            from euroleague_api.boxscore_data import BoxScoreData
        except ImportError as e:
            raise RuntimeError("Λείπει το πακέτο euroleague-api") from e
        played = storage.read_sql(conn, "SELECT gamecode FROM basket_games WHERE competition=? AND season=? "
                                        "AND played=1 ORDER BY gamecode", (comp, season))
        have = set(storage.read_sql(conn, "SELECT DISTINCT gamecode FROM basket_player_box "
                                          "WHERE competition=? AND season=?", (comp, season))["gamecode"])
        todo = [int(g) for g in played["gamecode"] if int(g) not in have]
        if max_games:
            todo = todo[:max_games]
        if not todo:
            return dict(rows_fetched=0, rows_written=0, rows_new=0, message="κανένας νέος αγώνας")
        bs = BoxScoreData(comp)
        per_game = (getattr(bs, "get_players_boxscore_stats", None) or getattr(bs, "get_player_boxscore_stats_data", None))
        failed, frames = [], []
        if per_game is not None:
            for gcode in todo:
                try:
                    frames.append(per_game(season, gcode))
                except Exception as e:
                    failed.append(f"{gcode}:{type(e).__name__}:{str(e)[:80]}")
                time.sleep(config.EL_BOX_DELAY_S)
        else:
            per_season = (getattr(bs, "get_players_boxscore_stats_single_season", None) or getattr(bs, "get_player_boxscore_stats_single_season", None))
            if per_season is None:
                methods = [m for m in dir(bs) if m.startswith("get_")]
                raise RuntimeError(f"Μη αναμενόμενη έκδοση euroleague-api. Μέθοδοι: {methods}")
            frames.append(per_season(season))
        if not frames:
            return dict(rows_fetched=0, rows_written=0, rows_new=0, status="error",
                        message=f"απέτυχαν όλοι: {failed[:10]}")
        raw_box = pd.concat(frames, ignore_index=True)
        log.warning("EuroLeague box columns: %s", list(raw_box.columns))
        box = dc.clean_el_box(raw_box, comp, season, storage.utcnow())
        box = box[box["gamecode"].isin(todo)]
        new = storage.upsert(conn, "basket_player_box", box, ["game_id", "player_id"])
        storage.upsert(conn, "basket_team_games", dc.derive_team_games(box), ["game_id", "team_code"])
        return dict(rows_fetched=len(box), rows_written=len(box), rows_new=new,
                    message=f"games={len(todo)}; failed={len(failed)} {failed[:5]}; "
                            f"qc={int(box['qc_flags'].ne('').sum())}")
    _job(conn, "euroleague", f"{comp}{season}/box", fn)


def refresh_quality(conn):
    m = storage.read_sql(conn, "SELECT * FROM football_matches")
    closing = set(storage.read_sql(
        conn, "SELECT match_id FROM football_odds_hist WHERE psc_h IS NOT NULL OR avgc_h IS NOT NULL")["match_id"])
    fq = dc.football_quality(m, closing)
    games = storage.read_sql(conn, "SELECT * FROM basket_games")
    box = storage.read_sql(conn, "SELECT game_id, player_id, qc_flags FROM basket_player_box")
    tg = storage.read_sql(conn, "SELECT * FROM basket_team_games")
    bq = dc.basketball_quality(games, box, tg) if not games.empty else pd.DataFrame()
    if not fq.empty:
        storage.replace_table(conn, "quality_football", fq)
    if not bq.empty:
        storage.replace_table(conn, "quality_basketball", bq)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    fq.to_csv(config.DATA_DIR / "quality_football.csv", index=False)
    bq.to_csv(config.DATA_DIR / "quality_basketball.csv", index=False)
    return fq, bq


def main(argv=None):
    p = argparse.ArgumentParser(description="BETIQ data collector")
    p.add_argument("--all", action="store_true")
    p.add_argument("--football", action="store_true")
    p.add_argument("--basketball", action="store_true")
    p.add_argument("--seasons", nargs="*")
    p.add_argument("--leagues", nargs="*")
    p.add_argument("--no-extra", action="store_true")
    p.add_argument("--el-seasons", nargs="*", type=int)
    p.add_argument("--max-box-games", type=int, default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    do_fb = a.all or a.football or not a.basketball
    do_bb = a.all or a.basketball or not a.football
    conn, http = storage.connect(), HttpClient()
    try:
        if do_fb:
            collect_fd_main(conn, http, a.seasons, a.leagues)
            if not a.no_extra and not a.leagues:
                collect_fd_extra(conn, http)
            collect_fd_fixtures(conn, http)
            collect_clubelo(conn, http)
            collect_fdorg(conn, http)
        if do_bb:
            for comp in config.EL_COMPETITIONS:
                for season in a.el_seasons or config.EL_SEASONS:
                    collect_el_schedule(conn, http, comp, season)
                    collect_el_boxscores(conn, comp, season, a.max_box_games)
        storage.housekeeping(conn)
        refresh_quality(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
