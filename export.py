"""BETIQ 2.0 — εξάγει όλα τα δεδομένα σε site/data.json. Η εφαρμογή είναι στατική σελίδα: γρήγορη, χωρίς server."""
import json, math, pathlib, time
import numpy as np
import pandas as pd
from scipy.stats import poisson

import crests, more_leagues as ml, odds_api as oa, paper, predictions as pr, recommend as rc, storage
import ui_data as ud, value_engine as ve

SITE = pathlib.Path("site")


def iso(x):
    t = pd.Timestamp(x)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 5)
    if isinstance(x, pd.Timestamp):
        return iso(x)
    return x


def retry_crests(conn, teams):
    have = crests.all_urls(conn)
    for s, t in teams:
        if (s, t) in have or s != "football":
            continue
        for title in (f"{t} F.C.", f"{t} FC", f"1. {t}", t):
            try:
                js = crests._get({"action": "query", "format": "json", "formatversion": 2, "titles": title, "redirects": 1,
                                  "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 96, "pilicense": "any"})
                src = next((p["thumbnail"]["source"] for p in js.get("query", {}).get("pages", []) if p.get("thumbnail")), None)
            except Exception:
                src = None
            if src:
                with conn:
                    conn.execute("INSERT OR REPLACE INTO crests VALUES (?,?,?,?)", (s, t, src, storage.utcnow()))
                break
            time.sleep(0.4)


def quality():
    out = []
    for div in ud.FD_ORDER:
        try:
            df = ml._hist(div)
            if df is None:
                continue
            df = df.dropna(subset=["FTHG", "FTAG", "HomeTeam", "AwayTeam"]).copy()
            df["d"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            df = df.dropna(subset=["d"])
            cut = df["d"].max() - pd.Timedelta(days=90)
            tr, te = df[df["d"] < cut], df[df["d"] >= cut]
            if len(te) < 30 or len(tr) < 100:
                continue
            mod = ml._fit(tr.drop(columns=["d"]))
            llm, llk, am, ak, n = [], [], 0, 0, 0
            k = np.arange(11)
            for r in te.to_dict("records"):
                h, a = str(r["HomeTeam"]).strip(), str(r["AwayTeam"]).strip()
                if h not in mod["ix"] or a not in mod["ix"]:
                    continue
                H, X, A = ud._num(r, "AvgH", "B365H"), ud._num(r, "AvgD", "B365D"), ud._num(r, "AvgA", "B365A")
                if not (H and X and A):
                    continue
                q = ve.devig_power([H, X, A])
                if q is None:
                    continue
                i, j = mod["ix"][h], mod["ix"][a]
                lh = mod["base"] * mod["g"] * mod["att"][i] * mod["de"][j]
                la = mod["base"] * mod["att"][j] * mod["de"][i]
                M = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
                M /= M.sum()
                I, J = np.indices(M.shape)
                pm = [M[I > J].sum(), M[I == J].sum(), M[I < J].sum()]
                pk = [float(v) for v in q]
                res = 0 if r["FTHG"] > r["FTAG"] else 1 if r["FTHG"] == r["FTAG"] else 2
                llm.append(-math.log(max(pm[res], 1e-9)))
                llk.append(-math.log(max(pk[res], 1e-9)))
                am += int(int(np.argmax(pm)) == res)
                ak += int(int(np.argmax(pk)) == res)
                n += 1
            if n >= 30:
                out.append(dict(comp=ud.comp_name(div), n=n, ll_model=float(np.mean(llm)), ll_market=float(np.mean(llk)),
                                acc_model=am / n, acc_market=ak / n))
        except Exception as ex:
            print("   (ποιότητα μοντέλου)", div, ex)
    return out


def results(conn):
    out = {}
    try:
        d = ve._q(conn, "SELECT DISTINCT event_id, sport, commence_time FROM pred_log")
    except Exception:
        return out
    if d.empty:
        return out
    try:
        t = pd.to_datetime(d["commence_time"], utc=True, errors="coerce", format="mixed")
    except TypeError:
        t = pd.to_datetime(d["commence_time"], utc=True, errors="coerce")
    now = pd.Timestamp.now(tz="UTC")
    d = d[(t < now) & (t > now - pd.Timedelta(days=14))]
    for eid, sport in zip(d["event_id"], d["sport"]):
        try:
            sc = pr._score(conn, sport, eid)
        except Exception:
            sc = None
        if sc is not None:
            out[str(eid)] = [float(sc[0]), float(sc[1])]
    return out


def main(days=4):
    t0 = time.time()
    conn = storage.connect()
    data = ud.build_all(conn, days)
    print(f"Αγώνες: {len(data['events'])} ({time.time() - t0:.0f}s)")
    for f in (ud.log_predictions, paper.log):
        try:
            f(conn, data)
        except Exception as ex:
            print("   (καταγραφή)", ex)
    try:
        oa.link_events(conn)
        rc._link_basket(conn)
    except Exception:
        pass
    for f in (pr.settle, paper.settle):
        try:
            f(conn)
        except Exception as ex:
            print("   (έλεγχος αποτελεσμάτων)", ex)
    import el_extra
    el_extra.reset()
    xinfo = {}
    for e in data["events"]:
        if e["sport"] != "basketball":
            continue
        try:
            o2, xi = el_extra.build(conn, e)
            data["opts"][e["event_id"]] += o2
            if xi:
                xinfo[e["event_id"]] = xi
            print(f"   {e['match']}: +{len(o2)} επιλογές (handicap/παίκτες)"
                  + (f", απουσίες: {', '.join(xi['home']['absent'] + xi['away']['absent'])}" if xi and (xi['home']['absent'] or xi['away']['absent']) else ""))
        except Exception as ex_:
            print("   (EuroLeague)", e["match"], ex_)
    print("   στήλες αγώνων:", el_extra.DIAG.get("games_cols"))
    print("   πίνακας παικτών:", el_extra.DIAG.get("players"))
    teams = sorted({(e["sport"], e[s]) for e in data["events"] for s in ("home", "away")})
    t1 = time.time()
    crests.ensure(conn, teams, max_new=400)
    retry_crests(conn, teams)
    cu = crests.all_urls(conn)
    print(f"Σήματα: {sum(1 for t in teams if t in cu)} από {len(teams)} ({time.time() - t1:.0f}s)")
    events = []
    for e in data["events"]:
        eid = e["event_id"]
        os_ = data["opts"][eid]
        M = ud.MATS.get(eid)
        if M is None and e["sport"] == "football":
            try:
                M = ud._matrix(conn, dict(event_id=eid, sport="football", code=e["code"], home=e["home"], away=e["away"],
                                          match=e["match"], sort=e["when"], key=f"F|{eid}"))
            except Exception:
                M = None
        Mx = xg = None
        if M is not None:
            M = np.asarray(M, float)
            I, J = np.indices(M.shape)
            xg = [float((I * M).sum()), float((J * M).sum())]
            Ms = M[:8, :8] / M[:8, :8].sum()
            Mx = [round(float(v), 5) for v in Ms.flatten()]
        events.append(dict(
            id=eid, s=e["sport"][0], c=e["code"], h=e["home"], a=e["away"], t=iso(e["when"]),
            hl=cu.get((e["sport"], e["home"]), ""), al=cu.get((e["sport"], e["away"]), ""),
            info=data["info"][eid].get("text", []), x=xinfo.get(eid), mk=any(o["src"] == "αγορά" for o in os_), M=Mx, xg=xg,
            o=[dict(k=o["key"], g=o["group"], m=o["market"], s=o["sel"], l=o["line"], n=o["label"], p=round(o["p"], 4),
                    pr=o.get("price"), b=o["betano"], src=1 if o["src"] == "αγορά" else 0, kd=o["kind"]) for o in os_]))
    comps = {}
    for e in data["events"]:
        comps.setdefault(e["code"], dict(code=e["code"], name=e["comp"], rank=ud.comp_rank(e["code"]), sport=e["sport"]))
    opp = ud.opportunities(data)
    ready = [dict(name=r["name"], legs=[l["key"] for l in r["legs"]], p=r["p"], odds=r["odds"]) for r in ud.ready_slips(data)]
    s = paper.stats(conn)
    pap = {k: s[k] for k in ("n", "open", "won", "staked", "profit", "roi", "balance", "clv", "clv_n", "t", "verdict")}
    pap["curve"] = ([[iso(i), float(v)] for i, v in zip(s["curve"].index, s["curve"].iloc[:, 0])]
                    if not s["curve"].empty else [])
    cal = paper.calibration(conn)
    calib = ([dict(bin=str(i), n=int(r["Προβλέψεις"]), said=float(r["Είπαμε"]), came=float(r["Βγήκε"]))
              for i, r in cal.iterrows()] if not cal.empty else [])

    def br(by):
        b = paper.breakdown(conn, by)
        return ([dict(name=str(i), n=int(r["Προβλέψεις"]), hit=r["Πέτυχαν"], exp=r["Αναμενόταν"]) for i, r in b.iterrows()]
                if not b.empty else [])

    t2 = time.time()
    q = quality()
    print(f"Έλεγχος μοντέλου σε {len(q)} πρωταθλήματα ({time.time() - t2:.0f}s)")
    out = dict(generated=iso(pd.Timestamp.now(tz="UTC")),
               updated_odds=iso(data["updated"]) if data["updated"] else None,
               comps=sorted(comps.values(), key=lambda c: c["rank"]), events=events,
               picks=dict(value=[o["key"] for o in opp], near=[o["key"] for o in ud.near_list(data)[:10]],
                          stake={o["key"]: ud.stake(o) for o in opp}),
               ready=ready, paper=pap, calib=calib, br_league=br("league"), br_market=br("market"), quality=q,
               results=results(conn))
    SITE.mkdir(exist_ok=True)
    txt = json.dumps(clean(out), ensure_ascii=False, separators=(",", ":"))
    (SITE / "data.json").write_text(txt, encoding="utf-8")
    print(f"site/data.json: {len(txt) / 1024:.0f} KB · {len(events)} αγώνες · {sum(len(e['o']) for e in events)} επιλογές · "
          f"{len(out['picks']['value'])} που αξίζουν · {len(out['results'])} αποτελέσματα · σύνολο {time.time() - t0:.0f}s")
    for qq in q:
        print(f"   {qq['comp']:32s} αγώνες {qq['n']:3d} · λάθος μοντέλου {qq['ll_model']:.3f} · λάθος εταιρειών {qq['ll_market']:.3f}")


if __name__ == "__main__":
    main()
