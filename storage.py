"""BETIQ — αποθήκευση σε SQLite."""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config

for _t in (np.int64, np.int32, np.int16, np.int8):
    sqlite3.register_adapter(_t, int)
for _t in (np.float64, np.float32):
    sqlite3.register_adapter(_t, float)
sqlite3.register_adapter(np.bool_, int)

_ODDS_COLS = ",\n    ".join(f"{c} REAL" for c in config.FD_ODDS_MAP.values())

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS ingestion_log (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL, scope TEXT,
    started_at TEXT NOT NULL, finished_at TEXT, status TEXT,
    rows_fetched INTEGER, rows_written INTEGER, rows_new INTEGER, message TEXT
);
CREATE TABLE IF NOT EXISTS football_matches (
    match_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL, competition_code TEXT NOT NULL,
    country TEXT, competition_name TEXT, season TEXT,
    match_date TEXT NOT NULL, kickoff TEXT,
    home_team TEXT NOT NULL, away_team TEXT NOT NULL,
    status TEXT NOT NULL,
    home_goals REAL, away_goals REAL, result TEXT,
    ht_home_goals REAL, ht_away_goals REAL, ht_result TEXT,
    home_shots REAL, away_shots REAL, home_sot REAL, away_sot REAL,
    home_fouls REAL, away_fouls REAL, home_corners REAL, away_corners REAL,
    home_yellow REAL, away_yellow REAL, home_red REAL, away_red REAL,
    referee TEXT, qc_flags TEXT, fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_fm_comp ON football_matches(competition_code, season);
CREATE INDEX IF NOT EXISTS ix_fm_date ON football_matches(match_date);
CREATE TABLE IF NOT EXISTS football_odds_hist (
    match_id TEXT PRIMARY KEY,
    {_ODDS_COLS},
    fetched_at TEXT
);
CREATE TABLE IF NOT EXISTS club_elo (
    snapshot_date TEXT NOT NULL, club TEXT NOT NULL, country TEXT,
    level REAL, elo REAL, rank REAL,
    PRIMARY KEY (snapshot_date, club)
);
CREATE TABLE IF NOT EXISTS basket_games (
    game_id TEXT PRIMARY KEY,
    competition TEXT NOT NULL, season INTEGER NOT NULL, gamecode INTEGER NOT NULL,
    round TEXT, phase TEXT, game_date TEXT,
    home_code TEXT, home_team TEXT, away_code TEXT, away_team TEXT,
    home_score REAL, away_score REAL, played INTEGER NOT NULL,
    source_id TEXT NOT NULL, qc_flags TEXT, fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS basket_player_box (
    game_id TEXT NOT NULL, competition TEXT NOT NULL, season INTEGER NOT NULL, gamecode INTEGER NOT NULL,
    player_id TEXT NOT NULL, player_name TEXT, team_code TEXT, is_home INTEGER, is_starter INTEGER,
    minutes REAL, pts REAL, fg2m REAL, fg2a REAL, fg3m REAL, fg3a REAL, ftm REAL, fta REAL,
    oreb REAL, dreb REAL, reb REAL, ast REAL, stl REAL, tov REAL, blk REAL, blk_against REAL,
    pf REAL, fouls_drawn REAL, pir REAL, plus_minus REAL,
    qc_flags TEXT, fetched_at TEXT NOT NULL,
    PRIMARY KEY (game_id, player_id)
);
CREATE TABLE IF NOT EXISTS basket_team_games (
    game_id TEXT NOT NULL, competition TEXT NOT NULL, season INTEGER NOT NULL,
    team_code TEXT NOT NULL, opp_code TEXT, is_home INTEGER,
    pts REAL, opp_pts REAL, fga REAL, fg3m REAL, fg3a REAL, fta REAL, oreb REAL, dreb REAL,
    tov REAL, ast REAL, stl REAL, blk REAL, poss REAL, pace REAL, ortg REAL, drtg REAL,
    PRIMARY KEY (game_id, team_code)
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path=None) -> sqlite3.Connection:
    p = Path(path or config.DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, timeout=30)
    conn.executescript(SCHEMA)
    have = {r[1] for r in conn.execute("PRAGMA table_info(football_odds_hist)")}
    for c in config.FD_ODDS_MAP.values():
        if c not in have:
            conn.execute(f"ALTER TABLE football_odds_hist ADD COLUMN {c} REAL")
    conn.commit()
    return conn


def _py(v):
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def upsert(conn, table, df, keys, update_where=None) -> int:
    if df is None or df.empty:
        return 0
    cols = list(df.columns)
    non_keys = [c for c in cols if c not in keys]
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    if non_keys:
        sql += f" ON CONFLICT({', '.join(keys)}) DO UPDATE SET " + ", ".join(f"{c}=excluded.{c}" for c in non_keys)
        if update_where:
            sql += f" WHERE {update_where}"
    else:
        sql += " ON CONFLICT DO NOTHING"
    rows = [tuple(_py(v) for v in r) for r in df.itertuples(index=False, name=None)]
    before = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    with conn:
        conn.executemany(sql, rows)
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] - before


def read_sql(conn, sql, params=()):
    return pd.read_sql_query(sql, conn, params=params)


def replace_table(conn, name, df):
    df.to_sql(name, conn, if_exists="replace", index=False)


def start_run(conn, source_id, scope):
    with conn:
        cur = conn.execute(
            "INSERT INTO ingestion_log(source_id, scope, started_at, status) VALUES (?, ?, ?, 'running')",
            (source_id, scope, utcnow()))
    return cur.lastrowid


def finish_run(conn, run_id, status, rows_fetched=None, rows_written=None, rows_new=None, message=None):
    with conn:
        conn.execute(
            "UPDATE ingestion_log SET finished_at=?, status=?, rows_fetched=?, rows_written=?, rows_new=?, message=? "
            "WHERE run_id=?", (utcnow(), status, rows_fetched, rows_written, rows_new, message, run_id))


def housekeeping(conn):
    with conn:
        conn.execute("DELETE FROM football_matches WHERE status='scheduled' AND match_date < date('now', '-4 day')")
        conn.execute("DELETE FROM club_elo WHERE snapshot_date < date('now', ?)", (f"-{config.CLUBELO_KEEP_DAYS} day",))
        conn.execute("DELETE FROM ingestion_log WHERE run_id NOT IN "
                     "(SELECT run_id FROM ingestion_log ORDER BY run_id DESC LIMIT 5000)")


def ensure_local_db(max_age_h=6):
    url = os.getenv("BETIQ_DATA_URL")
    p = Path(config.DB_PATH)
    if not url:
        return "local" if p.exists() else "no_data"
    if p.exists() and time.time() - p.stat().st_mtime < max_age_h * 3600:
        return "fresh"
    try:
        r = requests.get(url, headers={"User-Agent": config.USER_AGENT}, timeout=120)
        r.raise_for_status()
        if not r.content.startswith(b"SQLite format 3\x00"):
            raise ValueError("Το αρχείο δεν είναι βάση SQLite")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".download")
        tmp.write_bytes(r.content)
        tmp.replace(p)
        return "downloaded"
    except (requests.RequestException, ValueError) as e:
        return "stale_local" if p.exists() else f"download_failed: {e}"
