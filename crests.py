"""Σήματα ομάδων: EuroLeague από το επίσημο API, ποδόσφαιρο από τη Wikipedia· αλλιώς αρχικά σε κύκλο."""
import base64, difflib, hashlib, re, time, unicodedata
import requests
import storage

UA = {"User-Agent": "BETIQ-personal/1.0 (personal, non-commercial sports app)"}
API = "https://en.wikipedia.org/w/api.php"
DDL = "CREATE TABLE IF NOT EXISTS crests (sport TEXT, team TEXT, url TEXT, fetched_at TEXT, PRIMARY KEY (sport, team))"
SKIP = {"fc", "cf", "ac", "as", "sc", "bc", "sk", "fk", "afc", "de", "la", "the", "club", "ss", "us"}
S = requests.Session()
S.headers.update(UA)


class Busy(Exception):
    pass


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def initials(team):
    words = [w for w in re.split(r"[\s\-\.]+", str(team)) if w and w[0].isalpha() and w.lower() not in SKIP]
    ini = ("".join(w[0] for w in words[:2]) or str(team)[:2]).upper()
    hue = int(hashlib.md5(str(team).encode()).hexdigest()[:2], 16) * 360 // 256
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><circle cx="32" cy="32" r="30" '
           f'fill="hsl({hue},55%,40%)"/><text x="32" y="41" font-family="Arial,sans-serif" font-size="24" '
           f'font-weight="700" fill="#fff" text-anchor="middle">{ini}</text></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()


def _walk(x, out):
    if isinstance(x, dict):
        img = x.get("images")
        if isinstance(img, dict) and img.get("crest") and x.get("name"):
            out.setdefault(_norm(x["name"]), img["crest"])
            for k in ("editorialName", "abbreviatedName", "alias"):
                if isinstance(x.get(k), str):
                    out.setdefault(_norm(x[k]), img["crest"])
        for v in x.values():
            _walk(v, out)
    elif isinstance(x, list):
        for v in x:
            _walk(v, out)


def _el_crests():
    out = {}
    for comp in ("E", "U"):
        for kind in ("clubs", "games"):
            try:
                r = S.get(f"https://api-live.euroleague.net/v2/competitions/{comp}/seasons/{comp}2026/{kind}", timeout=20)
                if r.ok:
                    _walk(r.json(), out)
            except Exception:
                pass
    return out


def _get(params):
    for k in range(5):
        r = S.get(API, params=params, timeout=20)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 * (k + 1))
            continue
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            time.sleep(3 * (k + 1))
            continue
        return js
    raise Busy()


def _wiki(team, sport):
    word = "football" if sport == "football" else "basketball"
    for q in (f"{team} {word} club", f"{team} {word}", str(team)):
        js = _get({"action": "query", "format": "json", "formatversion": 2, "generator": "search", "gsrsearch": q,
                   "gsrlimit": 5, "prop": "pageimages|description", "piprop": "thumbnail", "pithumbsize": 96,
                   "pilicense": "any", "maxlag": 5})
        pages = sorted(js.get("query", {}).get("pages", []), key=lambda p: p.get("index", 99))
        for p in pages:
            d = (p.get("description") or "").lower()
            if word in d and "american football" not in d and "women" not in d and p.get("thumbnail", {}).get("source"):
                return p["thumbnail"]["source"]
        time.sleep(0.5)
    return None


def ensure(conn, teams, max_new=200, pause=0.8):
    with conn:
        conn.execute(DDL)
    have = {(r[0], r[1]) for r in conn.execute("SELECT sport, team FROM crests")}
    todo = [t for t in dict.fromkeys(tuple(t) for t in teams) if t not in have][:max_new]
    if not todo:
        return 0
    el = _el_crests() if any(s == "basketball" for s, _ in todo) else {}
    done = 0
    for sport, team in todo:
        url = None
        if sport == "basketball" and el:
            k = _norm(team)
            m = difflib.get_close_matches(k, list(el), 1, 0.75)
            url = el.get(k) or (el[m[0]] if m else None)
        if not url:
            try:
                url = _wiki(team, sport)
            except Exception:
                continue          # η Wikipedia αρνήθηκε: δεν αποθηκεύουμε τίποτα, ξαναδοκιμάζει την επόμενη φορά
            time.sleep(pause)
        with conn:
            conn.execute("INSERT OR REPLACE INTO crests VALUES (?,?,?,?)", (sport, team, url or "", storage.utcnow()))
        done += 1
    return done


def all_urls(conn):
    with conn:
        conn.execute(DDL)
    return {(r[0], r[1]): r[2] for r in conn.execute("SELECT sport, team, url FROM crests WHERE url != ''")}
