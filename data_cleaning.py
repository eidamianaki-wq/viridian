"""BETIQ — καθαρισμός, έλεγχοι ποιότητας και παράγωγα δεδομένα."""
from __future__ import annotations

import hashlib
import io
from datetime import date

import numpy as np
import pandas as pd

import config

FOOTBALL_COLS = [
    "match_id", "source_id", "competition_code", "country", "competition_name", "season",
    "match_date", "kickoff", "home_team", "away_team", "status",
    "home_goals", "away_goals", "result", "ht_home_goals", "ht_away_goals", "ht_result",
    "home_shots", "away_shots", "home_sot", "away_sot", "home_fouls", "away_fouls",
    "home_corners", "away_corners", "home_yellow", "away_yellow", "home_red", "away_red",
    "referee", "qc_flags", "fetched_at",
]
NUMERIC_COLS = [
    "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
    "home_shots", "away_shots", "home_sot", "away_sot", "home_fouls", "away_fouls",
    "home_corners", "away_corners", "home_yellow", "away_yellow", "home_red", "away_red",
]
FD_MAIN_MAP = {
    "Date": "match_date", "Time": "kickoff", "HomeTeam": "home_team", "AwayTeam": "away_team",
    "FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
    "HTHG": "ht_home_goals", "HTAG": "ht_away_goals", "HTR": "ht_result",
    "HS": "home_shots", "AS": "away_shots", "HST": "home_sot", "AST": "away_sot",
    "HF": "home_fouls", "AF": "away_fouls", "HC": "home_corners", "AC": "away_corners",
    "HY": "home_yellow", "AY": "away_yellow", "HR": "home_red", "AR": "away_red",
    "Referee": "referee",
}
FD_EXTRA_MAP = {"Date": "match_date", "Time": "kickoff", "Home": "home_team", "Away": "away_team",
                "HG": "home_goals", "AG": "away_goals", "Res": "result", "Season": "season"}


def make_match_id(comp, d, home, away):
    return hashlib.sha1(f"{comp}|{d}|{home}|{away}".encode()).hexdigest()[:16]


def _norm_text(s):
    return s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def _parse_dates(s, iso=False):
    s = s.astype("string").str.strip()
    if iso:
        return pd.to_datetime(s, format="ISO8601", errors="coerce")
    return pd.to_datetime(s, dayfirst=True, errors="coerce", format="mixed")


def _require(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Λείπουν στήλες {missing}. Διαθέσιμες: {list(df.columns)[:40]}")


def _pick(df, candidates, required=True):
    low = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    if required:
        raise KeyError(f"Δεν βρέθηκε καμία από τις στήλες {candidates}. Διαθέσιμες: {list(df.columns)[:60]}")
    return None


def _to_flag(s):
    return s.astype(str).str.strip().str.lower().map(
        {"true": 1, "1": 1, "1.0": 1, "false": 0, "0": 0, "0.0": 0})


def read_fd_csv(raw):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    bad = []
    try:
        df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines=lambda line: bad.append(line))
    except pd.errors.EmptyDataError:
        return pd.DataFrame(), 0
    df.columns = [str(c).replace("\ufeff", "").replace("ï»¿", "").strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].dropna(how="all")
    return df, len(bad)


def _prepare(out, iso=False):
    out = out.copy()
    for c in ("home_team", "away_team"):
        out[c] = _norm_text(out[c])
    dt = _parse_dates(out["match_date"], iso)
    keep = (dt.notna() & out["home_team"].notna() & out["away_team"].notna()
            & out["home_team"].ne("") & out["away_team"].ne("")).fillna(False).astype(bool)
    out = out.loc[keep].copy()
    out["match_date"] = dt.loc[keep].dt.strftime("%Y-%m-%d")
    out["match_id"] = [make_match_id(c, d, h, a) for c, d, h, a in
                       zip(out["competition_code"], out["match_date"], out["home_team"], out["away_team"])]
    return out, int((~keep).sum())


def validate_football(df):
    df = df.copy()
    flags = [[] for _ in range(len(df))]

    def mark(mask, name, null_cols=(), invalid=False):
        m = pd.Series(mask, index=df.index).fillna(False).astype(bool).to_numpy()
        if not m.any():
            return
        for i in np.flatnonzero(m):
            flags[i].append(name)
        if null_cols:
            df.loc[m, list(null_cols)] = np.nan
        if invalid:
            df.loc[m, "status"] = "invalid"

    played = df["status"].eq("played").to_numpy()
    hg, ag = df["home_goals"], df["away_goals"]
    mark(played & ~(hg.between(0, 15) & ag.between(0, 15)), "goals_out_of_range", invalid=True)
    mark(played & ((hg % 1 != 0) | (ag % 1 != 0)), "goals_not_integer", invalid=True)
    exp = np.select([hg > ag, hg < ag], ["H", "A"], default="D")
    res = df["result"].astype("string").str.strip().str.upper()
    mark(played & res.notna() & (res != pd.Series(exp, index=df.index)), "result_mismatch", invalid=True)
    df["result"] = np.where(played, exp, None)

    mark(played & ((df["ht_home_goals"] > hg) | (df["ht_away_goals"] > ag)), "ht_gt_ft",
         null_cols=("ht_home_goals", "ht_away_goals"))
    hth, hta = df["ht_home_goals"], df["ht_away_goals"]
    ht_ok = (hth.notna() & hta.notna()).to_numpy()
    df["ht_result"] = np.where(ht_ok, np.select([hth > hta, hth < hta], ["H", "A"], default="D"), None)

    for side in ("home", "away"):
        mark(df[f"{side}_sot"] > df[f"{side}_shots"], f"{side}_sot_gt_shots",
             null_cols=(f"{side}_shots", f"{side}_sot"))
    limits = {"shots": 60, "sot": 30, "corners": 30, "fouls": 50, "yellow": 12, "red": 5}
    for stat, hi in limits.items():
        for side in ("home", "away"):
            c = f"{side}_{stat}"
            mark(df[c].notna() & ~df[c].between(0, hi), f"{c}_out_of_range", null_cols=(c,))

    mark(df["home_team"] == df["away_team"], "same_teams", invalid=True)
    md = pd.to_datetime(df["match_date"], errors="coerce")
    today = pd.Timestamp(date.today())
    mark(played & (md > today + pd.Timedelta(days=1)), "played_in_future", invalid=True)
    mark(df["status"].eq("scheduled") & (md < today - pd.Timedelta(days=3)), "stale_fixture")
    df["qc_flags"] = [";".join(f) for f in flags]
    return df


def _finalize(prepared, fetched_at):
    df = prepared.copy()
    for c in FOOTBALL_COLS:
        if c not in df.columns:
            df[c] = np.nan
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["status"] = np.where(df["home_goals"].notna() & df["away_goals"].notna(), "played", "scheduled")
    df = validate_football(df)
    n = len(df)
    df = df.drop_duplicates("match_id", keep="last")
    df["fetched_at"] = fetched_at
    return df[FOOTBALL_COLS].reset_index(drop=True), n - len(df)


def extract_fd_odds(raw_df, prepared, fetched_at):
    present = {k: v for k, v in config.FD_ODDS_MAP.items() if k in raw_df.columns}
    if not present or prepared.empty:
        return pd.DataFrame(), 0
    o = raw_df.loc[prepared.index, list(present)].rename(columns=present).apply(pd.to_numeric, errors="coerce")
    price_cols = [c for c in o.columns if "line" not in c]
    bad = o[price_cols].notna() & ~o[price_cols].apply(lambda s: s.between(1.001, 1000))
    n_bad = int(bad.to_numpy().sum())
    o[price_cols] = o[price_cols].mask(bad)
    for lc in [c for c in o.columns if "line" in c]:
        o[lc] = o[lc].where(o[lc].between(-10, 10))
    o.insert(0, "match_id", prepared["match_id"].to_numpy())
    o = o.dropna(how="all", subset=[c for c in o.columns if c != "match_id"])
    o = o.drop_duplicates("match_id", keep="last")
    o["fetched_at"] = fetched_at
    return o.reset_index(drop=True), n_bad


def _report(prepared_unusable, dupes, matches, bad_odds=0):
    return {"unusable_rows": prepared_unusable, "duplicates": dupes,
            "qc_flagged": int(matches["qc_flags"].ne("").sum()) if not matches.empty else 0,
            "invalid": int(matches["status"].eq("invalid").sum()) if not matches.empty else 0,
            "bad_odds_values": bad_odds}


def clean_fd_main(raw_df, code, season, fetched_at):
    if raw_df.empty:
        return pd.DataFrame(columns=FOOTBALL_COLS), pd.DataFrame(), _report(0, 0, pd.DataFrame())
    _require(raw_df, ["Date", "HomeTeam", "AwayTeam"])
    country, name = config.FD_MAIN_LEAGUES[code]
    present = {k: v for k, v in FD_MAIN_MAP.items() if k in raw_df.columns}
    out = raw_df[list(present)].rename(columns=present).assign(
        source_id="fd_couk", competition_code=code, country=country, competition_name=name, season=season)
    prepared, unusable = _prepare(out)
    odds, bad_odds = extract_fd_odds(raw_df, prepared, fetched_at)
    matches, dupes = _finalize(prepared, fetched_at)
    return matches, odds, _report(unusable, dupes, matches, bad_odds)


def clean_fd_extra(raw_df, code, fetched_at):
    if raw_df.empty:
        return pd.DataFrame(columns=FOOTBALL_COLS), pd.DataFrame(), _report(0, 0, pd.DataFrame())
    _require(raw_df, ["Date", "Home", "Away"])
    country, name = config.FD_EXTRA_LEAGUES[code]
    present = {k: v for k, v in FD_EXTRA_MAP.items() if k in raw_df.columns}
    out = raw_df[list(present)].rename(columns=present).assign(
        source_id="fd_couk", competition_code=code, country=country, competition_name=name)
    out["season"] = out["season"].astype("string").str.strip() if "season" in out else pd.NA
    prepared, unusable = _prepare(out)
    prepared = prepared[prepared["match_date"] >= config.EXTRA_MIN_DATE]
    odds, bad_odds = extract_fd_odds(raw_df, prepared, fetched_at)
    matches, dupes = _finalize(prepared, fetched_at)
    return matches, odds, _report(unusable, dupes, matches, bad_odds)


def clean_fd_fixtures(raw_df, kind, fetched_at):
    if raw_df.empty:
        return pd.DataFrame(columns=FOOTBALL_COLS), _report(0, 0, pd.DataFrame())
    if kind == "main":
        _require(raw_df, ["Div", "Date", "HomeTeam", "AwayTeam"])
        df = raw_df[raw_df["Div"].isin(list(config.FD_MAIN_LEAGUES))]
        out = pd.DataFrame(index=df.index)
        out["competition_code"] = df["Div"]
        out["home_team"], out["away_team"] = df["HomeTeam"], df["AwayTeam"]
        out["season"] = config.FD_CURRENT_SEASON
        lookup = config.FD_MAIN_LEAGUES
    else:
        _require(raw_df, ["Country", "Date", "Home", "Away"])
        to_code = {v[0]: k for k, v in config.FD_EXTRA_LEAGUES.items()}
        df = raw_df[raw_df["Country"].isin(list(to_code))]
        out = pd.DataFrame(index=df.index)
        out["competition_code"] = df["Country"].map(to_code)
        out["home_team"], out["away_team"] = df["Home"], df["Away"]
        out["season"] = "upcoming"
        lookup = config.FD_EXTRA_LEAGUES
    out["match_date"] = df["Date"]
    out["kickoff"] = df["Time"] if "Time" in df else None
    out["country"] = out["competition_code"].map(lambda c: lookup[c][0])
    out["competition_name"] = out["competition_code"].map(lambda c: lookup[c][1])
    out["source_id"] = "fd_couk"
    prepared, unusable = _prepare(out)
    matches, dupes = _finalize(prepared, fetched_at)
    matches = matches[matches["status"] == "scheduled"].reset_index(drop=True)
    return matches, _report(unusable, dupes, matches)


def clean_fdorg(payload, api_code, fetched_at):
    items = payload.get("matches") or []
    if not items:
        return pd.DataFrame(columns=FOOTBALL_COLS)
    code, country, name = config.FDORG_COMPETITIONS[api_code]
    df = pd.json_normalize(items)
    df = df[df["status"].isin(["FINISHED", "SCHEDULED", "TIMED"])]
    finished = df["status"].eq("FINISHED")

    def col(c):
        return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)

    hg = col("score.regularTime.home").fillna(col("score.fullTime.home")).where(finished)
    ag = col("score.regularTime.away").fillna(col("score.fullTime.away")).where(finished)
    ts = pd.to_datetime(df["utcDate"], utc=True, errors="coerce")
    start = df["season.startDate"].astype(str).str[:4] if "season.startDate" in df else pd.Series("", index=df.index)
    if code in ("WC", "EURO"):
        season = start
    else:
        season = start.map(lambda y: f"{int(y) % 100:02d}{(int(y) + 1) % 100:02d}" if y.isdigit() else None)
    out = pd.DataFrame(index=df.index)
    out["source_id"], out["competition_code"], out["country"], out["competition_name"] = "fd_org", code, country, name
    out["season"] = season
    out["match_date"] = ts.dt.strftime("%Y-%m-%d")
    out["kickoff"] = ts.dt.strftime("%H:%MZ")
    out["home_team"] = df.get("homeTeam.name")
    out["away_team"] = df.get("awayTeam.name")
    out["home_goals"], out["away_goals"] = hg, ag
    out["ht_home_goals"] = col("score.halfTime.home").where(finished)
    out["ht_away_goals"] = col("score.halfTime.away").where(finished)
    prepared, _ = _prepare(out, iso=True)
    matches, _ = _finalize(prepared, fetched_at)
    return matches


STAT_GROUPS = {
    "Ημίχρονο": ["ht_home_goals", "ht_away_goals"],
    "Σουτ": ["home_shots", "away_shots"],
    "Σουτ εστίας": ["home_sot", "away_sot"],
    "Κόρνερ": ["home_corners", "away_corners"],
    "Κάρτες": ["home_yellow", "away_yellow", "home_red", "away_red"],
    "Φάουλ": ["home_fouls", "away_fouls"],
}


def _football_grade(r):
    if r["Αγώνες"] == 0:
        return "—"
    core = min(r["% Σουτ"], r["% Σουτ εστίας"], r["% Κόρνερ"], r["% Κάρτες"])
    if r["% Έγκυρα"] >= 99 and r["% Ημίχρονο"] >= 98 and core >= 95 and r["% Closing odds"] >= 90:
        return "A — Πλήρη"
    if r["% Έγκυρα"] >= 99 and core >= 80:
        return "B — Σχεδόν πλήρη"
    if r["% Έγκυρα"] >= 98:
        return "C — Μόνο αποτελέσματα"
    return "D — Ελλιπή"


def football_quality(matches, closing_ids):
    if matches.empty:
        return pd.DataFrame()
    today = pd.Timestamp(date.today())
    base = matches[matches["status"].isin(["played", "invalid"])]
    rows = []
    for (comp, season), g in base.groupby(["competition_code", "season"]):
        p = g[g["status"].eq("played")]
        n = len(p)
        first = g.iloc[0]
        rec = {"Κωδικός": comp, "Χώρα": first["country"], "Διοργάνωση": first["competition_name"],
               "Σεζόν": season, "Πηγή": first["source_id"], "Αγώνες": n,
               "% Έγκυρα": round(100 * n / len(g), 1)}
        for label, cols in STAT_GROUPS.items():
            rec[f"% {label}"] = round(100 * p[cols].notna().all(axis=1).mean(), 1) if n else 0.0
        rec["% Closing odds"] = round(100 * p["match_id"].isin(closing_ids).mean(), 1) if n else 0.0
        apps = pd.concat([p["home_team"], p["away_team"]]).value_counts()
        rec["Ελάχ. αγώνες/ομάδα"] = int(apps.min()) if len(apps) else 0
        last = pd.to_datetime(p["match_date"]).max() if n else pd.NaT
        rec["Τελευταίος αγώνας"] = None if pd.isna(last) else last.date().isoformat()
        rec["Ημέρες από τελευταίο"] = None if pd.isna(last) else int((today - last).days)
        rec["QC σημάνσεις"] = int(g["qc_flags"].fillna("").ne("").sum())
        rec["Επαρκές δείγμα"] = rec["Ελάχ. αγώνες/ομάδα"] >= config.MIN_TEAM_MATCHES
        rec["Βαθμός"] = _football_grade(rec)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["Χώρα", "Διοργάνωση", "Σεζόν"]).reset_index(drop=True)


BOX_COLS = ["game_id", "competition", "season", "gamecode", "player_id", "player_name", "team_code",
            "is_home", "is_starter", "minutes", "pts", "fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta",
            "oreb", "dreb", "reb", "ast", "stl", "tov", "blk", "blk_against", "pf", "fouls_drawn",
            "pir", "plus_minus", "qc_flags", "fetched_at"]
TEAM_GAME_COLS = ["game_id", "competition", "season", "team_code", "opp_code", "is_home", "pts", "opp_pts",
                  "fga", "fg3m", "fg3a", "fta", "oreb", "dreb", "tov", "ast", "stl", "blk",
                  "poss", "pace", "ortg", "drtg"]


def parse_minutes(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().upper()
    if s == "DNP":
        return 0.0
    if s in ("", "NAN", "NONE"):
        return np.nan
    if ":" in s:
        try:
            m, sec = s.split(":")[:2]
            return int(m) + int(sec) / 60
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_el_games(raw, comp, season, fetched_at):
    gc = _pick(raw, ["gameCode", "gamecode", "code"])
    dt = _pick(raw, ["date", "utcDate", "localDate"], required=False)
    hc = _pick(raw, ["local.club.code", "homeTeam.code", "home.code"])
    ac = _pick(raw, ["road.club.code", "awayTeam.code", "away.code"])
    hn = _pick(raw, ["local.club.name", "local.club.editorialName", "homeTeam.name"], required=False)
    an = _pick(raw, ["road.club.name", "road.club.editorialName", "awayTeam.name"], required=False)
    hs = _pick(raw, ["local.score", "homeScore", "home.score"], required=False)
    as_ = _pick(raw, ["road.score", "awayScore", "away.score"], required=False)
    pl = _pick(raw, ["played", "isPlayed"], required=False)
    rd = _pick(raw, ["round", "round.round", "roundNumber"], required=False)
    ph = _pick(raw, ["phaseType.code", "phase.code", "phase"], required=False)

    df = raw[pd.to_numeric(raw[gc], errors="coerce").notna()].copy()
    code = pd.to_numeric(df[gc]).astype(int)

    def num(c):
        return pd.to_numeric(df[c], errors="coerce") if c else pd.Series(np.nan, index=df.index)

    def txt(c):
        return _norm_text(df[c]) if c else pd.Series(pd.NA, index=df.index, dtype="string")

    hs_v, as_v = num(hs), num(as_)
    played = df[pl].astype(str).str.lower().isin(["true", "1"]) if pl else (hs_v.fillna(0) + as_v.fillna(0)) > 0
    out = pd.DataFrame(index=df.index)
    out["game_id"] = [f"{comp}{season}_{c}" for c in code]
    out["competition"], out["season"], out["gamecode"] = comp, season, code
    out["round"], out["phase"] = txt(rd), txt(ph)
    out["game_date"] = (pd.to_datetime(df[dt], errors="coerce", utc=True).dt.strftime("%Y-%m-%d") if dt else None)
    out["home_code"], out["away_code"] = txt(hc), txt(ac)
    out["home_team"], out["away_team"] = txt(hn), txt(an)
    out["home_score"], out["away_score"] = hs_v.where(played), as_v.where(played)
    out["played"] = played.astype(int)
    out["source_id"] = "euroleague"
    flags = []
    for p, h, a, x, y in zip(played, hs_v, as_v, out["home_code"], out["away_code"]):
        f = []
        if p and (pd.isna(h) or pd.isna(a)):
            f.append("played_without_score")
        if p and h == a:
            f.append("tie_score")
        if pd.notna(x) and x == y:
            f.append("same_teams")
        flags.append(";".join(f))
    out["qc_flags"] = flags
    out["fetched_at"] = fetched_at
    return out.drop_duplicates("game_id", keep="last").reset_index(drop=True)


def clean_el_box(raw, comp, season, fetched_at):
    spec = {
        "gamecode": ["Gamecode", "GameCode", "gamecode"], "player_id": ["Player_ID", "PlayerId", "player_id"],
        "player_name": ["Player", "PlayerName"], "team_code": ["Team", "TeamCode"],
        "is_home": ["Home", "IsHome"], "is_starter": ["IsStarter"], "minutes": ["Minutes"],
        "pts": ["Points"], "fg2m": ["FieldGoalsMade2"], "fg2a": ["FieldGoalsAttempted2"],
        "fg3m": ["FieldGoalsMade3"], "fg3a": ["FieldGoalsAttempted3"],
        "ftm": ["FreeThrowsMade"], "fta": ["FreeThrowsAttempted"],
        "oreb": ["OffensiveRebounds"], "dreb": ["DefensiveRebounds"], "reb": ["TotalRebounds"],
        "ast": ["Assistances", "Assists"], "stl": ["Steals"], "tov": ["Turnovers"],
        "blk": ["BlocksFavour", "Blocks"], "blk_against": ["BlocksAgainst"],
        "pf": ["FoulsCommited", "FoulsCommitted"], "fouls_drawn": ["FoulsReceived"],
        "pir": ["Valuation", "PIR"], "plus_minus": ["Plusminus", "PlusMinus"],
    }
    required = {"gamecode", "player_id", "player_name", "team_code", "is_home", "minutes", "pts",
                "fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "tov", "blk"}
    out = pd.DataFrame(index=raw.index)
    for k, cands in spec.items():
        c = _pick(raw, cands, required=k in required)
        out[k] = raw[c] if c else np.nan
    out["player_id"] = _norm_text(out["player_id"])
    out["player_name"] = _norm_text(out["player_name"])
    out["team_code"] = _norm_text(out["team_code"])
    team_rows = (out["player_id"].isna() | out["player_id"].eq("")
                 | out["player_name"].str.upper().isin(["TEAM", "TOTAL", "TOTALS"])).fillna(True)
    out = out[~team_rows.astype(bool)].copy()
    out["minutes"] = out["minutes"].map(parse_minutes)
    out["is_home"], out["is_starter"] = _to_flag(out["is_home"]), _to_flag(out["is_starter"])
    for c in ["gamecode", "pts", "fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
              "stl", "tov", "blk", "blk_against", "pf", "fouls_drawn", "pir", "plus_minus"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out[out["gamecode"].notna()]
    out["gamecode"] = out["gamecode"].astype(int)
    out["reb"] = out["reb"].fillna(out["oreb"] + out["dreb"])
    out["competition"], out["season"] = comp, season
    out["game_id"] = [f"{comp}{season}_{g}" for g in out["gamecode"]]

    checks = {
        "pts_mismatch": (2 * out.fg2m + 3 * out.fg3m + out.ftm) != out.pts,
        "reb_mismatch": (out.oreb + out.dreb) != out.reb,
        "made_gt_att": (out.fg2m > out.fg2a) | (out.fg3m > out.fg3a) | (out.ftm > out.fta),
        "minutes_out_of_range": ~out.minutes.between(0, 60) & out.minutes.notna(),
    }
    flags = pd.Series("", index=out.index)
    for name, m in checks.items():
        m = m.fillna(False).astype(bool)
        flags[m] = flags[m].where(flags[m].eq(""), flags[m] + ";") + name
    out["qc_flags"] = flags
    out["fetched_at"] = fetched_at
    return out.drop_duplicates(["game_id", "player_id"], keep="last")[BOX_COLS].reset_index(drop=True)


def derive_team_games(box):
    if box.empty:
        return pd.DataFrame(columns=TEAM_GAME_COLS)
    agg_cols = ["pts", "fg2a", "fg3a", "fg3m", "fta", "oreb", "dreb", "tov", "ast", "stl", "blk"]
    g = box.groupby(["game_id", "competition", "season", "team_code"], as_index=False).agg(
        is_home=("is_home", "max"), **{c: (c, "sum") for c in agg_cols})
    g["fga"] = g["fg2a"] + g["fg3a"]
    g["poss"] = g["fga"] + 0.44 * g["fta"] - g["oreb"] + g["tov"]
    opp = g[["game_id", "team_code", "pts", "poss"]].rename(
        columns={"team_code": "opp_code", "pts": "opp_pts", "poss": "opp_poss"})
    m = g.merge(opp, on="game_id")
    m = m[m["team_code"] != m["opp_code"]]
    m = m[m.groupby("game_id")["team_code"].transform("count") == 2].copy()
    m["pace"] = (m["poss"] + m["opp_poss"]) / 2
    m["ortg"] = 100 * m["pts"] / m["pace"]
    m["drtg"] = 100 * m["opp_pts"] / m["pace"]
    return m[TEAM_GAME_COLS].reset_index(drop=True)


def basketball_quality(games, box, team_games):
    rows = []
    box_ids = set(box["game_id"]) if not box.empty else set()
    for (comp, season), g in games.groupby(["competition", "season"]):
        played = g[g["played"] == 1]
        n = len(played)
        has_box = played["game_id"].isin(box_ids)
        mismatch = 0
        tg = team_games[team_games["game_id"].isin(played["game_id"])] if not team_games.empty else team_games
        if not tg.empty:
            chk = tg.merge(played[["game_id", "home_score", "away_score"]], on="game_id")
            expected = np.where(chk["is_home"] == 1, chk["home_score"], chk["away_score"])
            mismatch = int((np.abs(chk["pts"] - expected) > 0.5).sum())
        bx = box[box["game_id"].isin(played["game_id"])] if not box.empty else box
        last = pd.to_datetime(played["game_date"], errors="coerce").max() if n else pd.NaT
        box_pct = round(100 * has_box.mean(), 1) if n else 0.0
        if n == 0:
            grade = "—"
        elif box_pct >= 98 and mismatch == 0:
            grade = "A — Πλήρη"
        elif box_pct >= 90:
            grade = "B — Σχεδόν πλήρη"
        else:
            grade = "C — Κυρίως αποτελέσματα"
        rows.append({
            "Διοργάνωση": config.EL_COMPETITIONS.get(comp, comp), "Κωδικός": comp,
            "Σεζόν": f"{season}-{(int(season) + 1) % 100:02d}", "Προγρ. αγώνες": len(g), "Παιγμένοι": n,
            "% με box score": box_pct, "Αποκλίσεις σκορ": mismatch,
            "Παίκτες": int(bx["player_id"].nunique()) if not bx.empty else 0,
            "QC σημάνσεις": int(bx["qc_flags"].fillna("").ne("").sum()) if not bx.empty else 0,
            "Τελευταίος αγώνας": None if pd.isna(last) else last.date().isoformat(), "Βαθμός": grade,
        })
    return pd.DataFrame(rows)



FIXTURE_REF_MAP = {"PSH": "ps_h", "PSD": "ps_d", "PSA": "ps_a", "P>2.5": "ps_o25", "P<2.5": "ps_u25",
                   "AHh": "ah_line", "PAHH": "ps_ahh", "PAHA": "ps_aha", "B365H": "b365_h", "B365D": "b365_d",
                   "B365A": "b365_a", "AvgH": "avg_h", "AvgD": "avg_d", "AvgA": "avg_a",
                   "MaxH": "max_h", "MaxD": "max_d", "MaxA": "max_a"}


def fixture_market_ref(raw_df, snapshot_at):
    """Τρέχουσες αποδόσεις αναφοράς (Pinnacle κ.ά.) για επερχόμενους αγώνες των κύριων πρωταθλημάτων."""
    need = {"Div", "Date", "HomeTeam", "AwayTeam"}
    if raw_df.empty or not need <= set(raw_df.columns) or "PSH" not in raw_df.columns:
        return pd.DataFrame()
    df = raw_df[raw_df["Div"].isin(list(config.FD_MAIN_LEAGUES))]
    out = pd.DataFrame(index=df.index)
    out["competition_code"], out["match_date"] = df["Div"], df["Date"]
    out["home_team"], out["away_team"] = df["HomeTeam"], df["AwayTeam"]
    prepared, _ = _prepare(out)
    if prepared.empty:
        return pd.DataFrame()
    present = {k: v for k, v in FIXTURE_REF_MAP.items() if k in df.columns}
    o = df.loc[prepared.index, list(present)].rename(columns=present).apply(pd.to_numeric, errors="coerce")
    for c in o.columns:
        if c != "ah_line":
            o[c] = o[c].where(o[c].between(1.001, 1000))
    o.insert(0, "match_id", prepared["match_id"].to_numpy())
    o["snapshot_at"] = snapshot_at
    return o.drop_duplicates("match_id", keep="last").reset_index(drop=True)
