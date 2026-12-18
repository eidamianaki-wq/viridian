"""BETIQ — Στάδιο 2Α: μοντέλα ποδοσφαίρου (Dixon-Coles, Elo)."""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import poisson

import config
import storage

log = logging.getLogger("betiq.football")

MODEL_DC, MODEL_ELO = "dixon_coles_v1", "elo_v1"
MAX_GOALS = 10
TRAIN_DAYS = 730
ELO_DAYS = 3650
HALF_LIFE_DAYS = 180
XI = np.log(2) / HALF_LIFE_DAYS
RIDGE = 1.0
MIN_LEAGUE_MATCHES = 120
ELO_K, ELO_HOME, ELO_INIT = 20.0, 65.0, 1500.0
OU_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)
TEAM_LINES = (0.5, 1.5, 2.5)
AH_LINES = tuple(float(x) for x in np.arange(-2.5, 2.51, 0.25).round(2))

DDL = """
CREATE TABLE IF NOT EXISTS football_predictions (
    match_id TEXT NOT NULL, model TEXT NOT NULL, market TEXT NOT NULL,
    selection TEXT NOT NULL, line REAL NOT NULL,
    prob REAL, prob_low REAL, prob_high REAL, fair_odds REAL, confidence TEXT,
    n_train INTEGER, data_asof TEXT, created_at TEXT, details TEXT,
    PRIMARY KEY (match_id, model, market, selection, line)
);
CREATE TABLE IF NOT EXISTS football_prediction_skips (
    match_id TEXT NOT NULL, model TEXT NOT NULL, reason TEXT, created_at TEXT,
    PRIMARY KEY (match_id, model)
);
"""


@dataclass
class DCFit:
    teams: list
    attack: np.ndarray
    defence: np.ndarray
    intercept: float
    home: float
    rho: float
    ht_share: object
    n_matches: int
    last_date: str
    converged: bool
    index: dict = field(init=False)

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.teams)}

    @property
    def params(self):
        return np.concatenate([self.attack, self.defence, [self.intercept, self.home, self.rho]])

    def rates(self, home_team, away_team):
        i, j = self.index[home_team], self.index[away_team]
        lam = np.exp(self.intercept + self.home + self.attack[i] - self.defence[j])
        mu = np.exp(self.intercept + self.attack[j] - self.defence[i])
        return float(lam), float(mu)


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam)
    m = (x == 0) & (y == 0); t[m] = 1 - lam[m] * mu[m] * rho
    m = (x == 0) & (y == 1); t[m] = 1 + lam[m] * rho
    m = (x == 1) & (y == 0); t[m] = 1 + mu[m] * rho
    m = (x == 1) & (y == 1); t[m] = 1 - rho
    return np.clip(t, 1e-10, None)


def _nll(p, hi, ai, x, y, w, n):
    att, dfn = p[:n], p[n:2 * n]
    gamma, home, rho = p[2 * n], p[2 * n + 1], p[2 * n + 2]
    lam = np.exp(gamma + home + att[hi] - dfn[ai])
    mu = np.exp(gamma + att[ai] - dfn[hi])
    ll = (np.log(_tau(x, y, lam, mu, rho))
          + x * np.log(lam) - lam - gammaln(x + 1)
          + y * np.log(mu) - mu - gammaln(y + 1))
    return -(w * ll).sum() + RIDGE * (att @ att + dfn @ dfn)


def fit_dixon_coles(train, teams=None, init=None, half_life=HALF_LIFE_DAYS):
    teams = teams or sorted(set(train["home_team"]) | set(train["away_team"]))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = train["home_team"].map(ix).to_numpy()
    ai = train["away_team"].map(ix).to_numpy()
    x = train["home_goals"].to_numpy(float)
    y = train["away_goals"].to_numpy(float)
    dates = pd.to_datetime(train["match_date"])
    last = dates.max()
    age = (last - dates).dt.days.to_numpy()
    w = np.exp(-np.log(2) / half_life * age) if half_life else np.ones(len(train))
    if init is not None:
        p0 = init.copy()
    else:
        level = np.log(max((x.mean() + y.mean()) / 2, 0.1))
        p0 = np.concatenate([np.zeros(2 * n), [level, 0.25, -0.05]])
    bounds = [(-3, 3)] * (2 * n) + [(-2, 2), (-1, 1), (-0.25, 0.25)]
    res = minimize(_nll, p0, args=(hi, ai, x, y, w, n), method="L-BFGS-B", bounds=bounds)
    att, dfn = res.x[:n].copy(), res.x[n:2 * n].copy()
    gamma = float(res.x[2 * n])
    ca, cd = att.mean(), dfn.mean()
    att -= ca
    dfn -= cd
    gamma += ca - cd
    ht = train.dropna(subset=["ht_home_goals", "ht_away_goals"])
    ft_goals = (ht["home_goals"] + ht["away_goals"]).sum()
    ht_share = (float((ht["ht_home_goals"] + ht["ht_away_goals"]).sum() / ft_goals)
                if len(ht) >= 50 and ft_goals > 0 else None)
    return DCFit(teams, att, dfn, gamma, float(res.x[2 * n + 1]), float(res.x[2 * n + 2]), ht_share,
                 len(train), last.date().isoformat(), bool(res.success))


def score_matrix(lam, mu, rho, max_goals=MAX_GOALS):
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    m[0, 0] *= 1 - lam * mu * rho
    m[0, 1] *= 1 + lam * rho
    m[1, 0] *= 1 + mu * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


def _ah(d, m, line):
    parts = [line - 0.25, line + 0.25] if round(abs(line) * 4) % 2 == 1 else [line]
    win = push = 0.0
    for p in parts:
        adj = d + p
        win += m[adj > 1e-9].sum() / len(parts)
        push += m[np.abs(adj) < 1e-9].sum() / len(parts)
    fair = (1 - push) / win if win > 0 else np.inf
    return float(win), float(push), float(1 - win - push), float(fair)


def _mk(out, market, sel, line, prob, fair=None, **extra):
    prob = float(prob)
    if fair is None:
        fair = 1 / prob if prob > 0 else np.inf
    out.append(dict(market=market, selection=sel, line=float(line), prob=prob,
                    fair_odds=float(fair), extra=extra))


def markets_from_matrix(m):
    g = np.arange(m.shape[0])
    H, A = np.meshgrid(g, g, indexing="ij")
    tot, diff = H + A, H - A
    ph, pdr, pa = m[diff > 0].sum(), m[diff == 0].sum(), m[diff < 0].sum()
    out = []
    _mk(out, "1X2", "H", 0, ph); _mk(out, "1X2", "D", 0, pdr); _mk(out, "1X2", "A", 0, pa)
    _mk(out, "DC", "1X", 0, ph + pdr); _mk(out, "DC", "12", 0, ph + pa); _mk(out, "DC", "X2", 0, pdr + pa)
    _mk(out, "DNB", "H", 0, ph / (ph + pa), push=float(pdr))
    _mk(out, "DNB", "A", 0, pa / (ph + pa), push=float(pdr))
    for L in OU_LINES:
        po = m[tot > L].sum()
        _mk(out, "OU", "O", L, po); _mk(out, "OU", "U", L, 1 - po)
    pb = m[(H > 0) & (A > 0)].sum()
    _mk(out, "BTTS", "Y", 0, pb); _mk(out, "BTTS", "N", 0, 1 - pb)
    for L in TEAM_LINES:
        p = m[H > L].sum(); _mk(out, "TEAM_H", "O", L, p); _mk(out, "TEAM_H", "U", L, 1 - p)
        p = m[A > L].sum(); _mk(out, "TEAM_A", "O", L, p); _mk(out, "TEAM_A", "U", L, 1 - p)
    for L in AH_LINES:
        for side, d in (("H", diff), ("A", -diff)):
            w, pu, lo, fair = _ah(d, m, L)
            eff = 1 / fair if np.isfinite(fair) and fair > 0 else 0.0
            _mk(out, "AH", side, L, eff, fair, win=w, push=pu, loss=lo)
    flat = m.ravel()
    for k in np.argsort(flat)[::-1][:8]:
        i, j = divmod(int(k), m.shape[1])
        _mk(out, "CS", f"{i}-{j}", 0, flat[k])
    return out


def ht_markets(lam, mu, share):
    g = np.arange(7)
    m = np.outer(poisson.pmf(g, lam * share), poisson.pmf(g, mu * share))
    m /= m.sum()
    H, A = np.meshgrid(g, g, indexing="ij")
    note = {"assumption": f"ανεξάρτητες Poisson, ποσοστό γκολ α' ημιχρόνου={share:.3f}"}
    out = []
    _mk(out, "HT_1X2", "H", 0, m[H > A].sum(), **note)
    _mk(out, "HT_1X2", "D", 0, m[H == A].sum(), **note)
    _mk(out, "HT_1X2", "A", 0, m[H < A].sum(), **note)
    for L in (0.5, 1.5):
        po = m[H + A > L].sum()
        _mk(out, "HT_OU", "O", L, po, **note); _mk(out, "HT_OU", "U", L, 1 - po, **note)
    return out


def fixture_markets(fit, home, away):
    lam, mu = fit.rates(home, away)
    out = markets_from_matrix(score_matrix(lam, mu, fit.rho))
    if fit.ht_share:
        out += ht_markets(lam, mu, fit.ht_share)
    return lam, mu, out


def elo_ratings(matches):
    r = {}
    diffs = []
    for h, a, hg, ag in matches[["home_team", "away_team", "home_goals", "away_goals"]].itertuples(index=False):
        rh, ra = r.get(h, ELO_INIT), r.get(a, ELO_INIT)
        d = rh + ELO_HOME - ra
        diffs.append(d)
        e = 1 / (1 + 10 ** (-d / 400))
        s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        gd = abs(hg - ag)
        mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        delta = ELO_K * mult * (s - e)
        r[h], r[a] = rh + delta, ra - delta
    return r, np.array(diffs)


def fit_elo_mapping(diffs, outcomes):
    d = diffs / 100

    def nll(p):
        b, c1, c2 = p[0], p[1], p[1] + np.exp(p[2])
        pa, pad = expit(c1 - b * d), expit(c2 - b * d)
        pr = np.select([outcomes == 0, outcomes == 1], [pa, pad - pa], 1 - pad)
        return -np.log(np.clip(pr, 1e-12, None)).sum()

    res = minimize(nll, np.array([0.5, -1.0, 0.0]), method="BFGS")
    b, c1, lg = res.x
    return float(b), float(c1), float(c1 + np.exp(lg))


def elo_probs(d, b, c1, c2):
    pa, pad = expit(c1 - b * d / 100), expit(c2 - b * d / 100)
    return float(1 - pad), float(pad - pa), float(pa)


def confidence_label(width, min_team_n):
    if width is None or not np.isfinite(width):
        return "Μη εκτιμημένη"
    lab = "Υψηλή" if width <= 0.08 else "Μέτρια" if width <= 0.15 else "Χαμηλή"
    if min_team_n < 15 and lab == "Υψηλή":
        lab = "Μέτρια"
    return lab


def load_played(conn, comp, as_of, days):
    start = (date.fromisoformat(as_of) - timedelta(days=days)).isoformat()
    return storage.read_sql(
        conn, "SELECT match_id, match_date, home_team, away_team, home_goals, away_goals, "
              "ht_home_goals, ht_away_goals FROM football_matches WHERE competition_code=? "
              "AND status='played' AND match_date>=? AND match_date<? ORDER BY match_date",
        (comp, start, as_of))


def predict_competition(conn, comp, as_of=None, days_ahead=7, n_boot=20, seed=0):
    as_of = as_of or date.today().isoformat()
    until = (date.fromisoformat(as_of) + timedelta(days=days_ahead)).isoformat()
    fx = storage.read_sql(conn, "SELECT match_id, home_team, away_team FROM football_matches "
                                "WHERE competition_code=? AND status='scheduled' AND match_date BETWEEN ? AND ?",
                          (comp, as_of, until))
    if fx.empty:
        return 0, 0
    hist = load_played(conn, comp, as_of, ELO_DAYS)
    train_start = (date.fromisoformat(as_of) - timedelta(days=TRAIN_DAYS)).isoformat()
    train = hist[hist["match_date"] >= train_start]
    counts = pd.concat([train["home_team"], train["away_team"]]).value_counts()
    created = storage.utcnow()
    preds, skips = [], []

    dc_fit, boots = None, []
    if len(train) >= MIN_LEAGUE_MATCHES:
        dc_fit = fit_dixon_coles(train)
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            idx = rng.integers(0, len(train), len(train))
            boots.append(fit_dixon_coles(train.iloc[idx], teams=dc_fit.teams, init=dc_fit.params))

    elo_r, elo_map = None, None
    if len(hist) >= 2 * MIN_LEAGUE_MATCHES:
        elo_r, diffs = elo_ratings(hist)
        outcomes = np.select([hist["home_goals"] < hist["away_goals"],
                              hist["home_goals"] == hist["away_goals"]], [0, 1], 2)
        burn = len(hist) // 4
        elo_map = fit_elo_mapping(diffs[burn:], outcomes[burn:])

    for row in fx.itertuples():
        nh, na = int(counts.get(row.home_team, 0)), int(counts.get(row.away_team, 0))
        min_n = min(nh, na)
        sample_issue = (f"ανεπαρκές δείγμα: {row.home_team}={nh}, {row.away_team}={na} αγώνες "
                        f"(ελάχ. {config.MIN_TEAM_MATCHES})") if min_n < config.MIN_TEAM_MATCHES else None
        if dc_fit is None:
            skips.append((row.match_id, MODEL_DC, f"λίγοι αγώνες λίγκας ({len(train)} < {MIN_LEAGUE_MATCHES})"))
        elif sample_issue:
            skips.append((row.match_id, MODEL_DC, sample_issue))
        else:
            lam, mu, mk = fixture_markets(dc_fit, row.home_team, row.away_team)
            boot_vals = {}
            for b in boots:
                for x in fixture_markets(b, row.home_team, row.away_team)[2]:
                    boot_vals.setdefault((x["market"], x["selection"], x["line"]), []).append(x["prob"])
            base = {"lambda": round(lam, 3), "mu": round(mu, 3), "rho": round(dc_fit.rho, 3),
                    "home_adv": round(dc_fit.home, 3), "half_life_days": HALF_LIFE_DAYS,
                    "train_days": TRAIN_DAYS, "min_team_matches": min_n, "n_boot": n_boot,
                    "converged": dc_fit.converged}
            for x in mk:
                if x["market"] == "AH" and not 0.15 < x["prob"] < 0.85:
                    continue
                bv = boot_vals.get((x["market"], x["selection"], x["line"]), [])
                lo, hi = (float(np.percentile(bv, 10)), float(np.percentile(bv, 90))) if len(bv) >= 5 \
                    else (np.nan, np.nan)
                preds.append(dict(match_id=row.match_id, model=MODEL_DC, market=x["market"],
                                  selection=x["selection"], line=x["line"], prob=x["prob"],
                                  prob_low=lo, prob_high=hi, fair_odds=x["fair_odds"],
                                  confidence=confidence_label(hi - lo, min_n), n_train=dc_fit.n_matches,
                                  data_asof=dc_fit.last_date, created_at=created,
                                  details=json.dumps({**base, **x["extra"]}, ensure_ascii=False)))
        if elo_r is None:
            skips.append((row.match_id, MODEL_ELO, f"λίγοι αγώνες ιστορικού ({len(hist)})"))
        elif sample_issue or row.home_team not in elo_r or row.away_team not in elo_r:
            skips.append((row.match_id, MODEL_ELO, sample_issue or "ομάδα χωρίς ιστορικό Elo"))
        else:
            d = elo_r[row.home_team] + ELO_HOME - elo_r[row.away_team]
            det = json.dumps({"elo_home": round(elo_r[row.home_team], 1), "elo_away": round(elo_r[row.away_team], 1),
                              "k": ELO_K, "home_adv": ELO_HOME,
                              "assumption": "νέες/ανερχόμενες ομάδες ξεκινούν από 1500"}, ensure_ascii=False)
            for sel, p in zip(("H", "D", "A"), elo_probs(d, *elo_map)):
                preds.append(dict(match_id=row.match_id, model=MODEL_ELO, market="1X2", selection=sel, line=0.0,
                                  prob=p, prob_low=np.nan, prob_high=np.nan, fair_odds=1 / p,
                                  confidence="Μη εκτιμημένη", n_train=len(hist),
                                  data_asof=hist["match_date"].max(), created_at=created, details=det))

    ids = fx["match_id"].tolist()
    marks = ",".join("?" * len(ids))
    with conn:
        conn.execute(f"DELETE FROM football_predictions WHERE match_id IN ({marks})", ids)
        conn.execute(f"DELETE FROM football_prediction_skips WHERE match_id IN ({marks})", ids)
    storage.upsert(conn, "football_predictions", pd.DataFrame(preds),
                   ["match_id", "model", "market", "selection", "line"])
    storage.upsert(conn, "football_prediction_skips",
                   pd.DataFrame(skips, columns=["match_id", "model", "reason"]).assign(created_at=created),
                   ["match_id", "model"])
    return len(preds), len(skips)


def main(argv=None):
    p = argparse.ArgumentParser(description="BETIQ football models")
    p.add_argument("--competitions", nargs="*")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--boot", type=int, default=20)
    p.add_argument("--as-of")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conn = storage.connect()
    conn.executescript(DDL)
    as_of = a.as_of or date.today().isoformat()
    until = (date.fromisoformat(as_of) + timedelta(days=a.days)).isoformat()
    comps = a.competitions or storage.read_sql(
        conn, "SELECT DISTINCT competition_code FROM football_matches WHERE status='scheduled' "
              "AND match_date BETWEEN ? AND ?", (as_of, until))["competition_code"].tolist()
    for c in comps:
        try:
            n_p, n_s = predict_competition(conn, c, as_of, a.days, a.boot)
            log.info("%-5s προβλέψεις=%d, παραλείψεις=%d", c, n_p, n_s)
        except Exception:
            log.exception("%s: αποτυχία μοντέλου", c)
    conn.close()


if __name__ == "__main__":
    main()
