"""BETIQ — ρυθμίσεις, μητρώο πηγών και δηλωμένη κάλυψη."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
DB_PATH = Path(os.getenv("BETIQ_DB", str(DATA_DIR / "betiq.db")))

USER_AGENT = "BETIQ/0.1 (personal, non-commercial sports research)"
HTTP_TIMEOUT = (10, 60)
POLITE_DELAY_S = 2.0
HOST_DELAY_S = {"api.football-data.org": 6.5}
CURRENT_MAX_AGE_H = 12
PAST_MAX_AGE_H = 24 * 30

FD_BASE = "https://www.football-data.co.uk"
FD_SEASONS = ["2223", "2324", "2425", "2526", "2627"]
FD_CURRENT_SEASON = "2627"
EXTRA_MIN_DATE = "2022-07-01"

FD_MAIN_LEAGUES = {
    "E0": ("England", "Premier League"), "E1": ("England", "Championship"),
    "E2": ("England", "League One"), "E3": ("England", "League Two"),
    "EC": ("England", "National League"),
    "SC0": ("Scotland", "Premiership"), "SC1": ("Scotland", "Championship"),
    "SC2": ("Scotland", "League One"), "SC3": ("Scotland", "League Two"),
    "D1": ("Germany", "Bundesliga"), "D2": ("Germany", "2. Bundesliga"),
    "I1": ("Italy", "Serie A"), "I2": ("Italy", "Serie B"),
    "SP1": ("Spain", "La Liga"), "SP2": ("Spain", "Segunda División"),
    "F1": ("France", "Ligue 1"), "F2": ("France", "Ligue 2"),
    "N1": ("Netherlands", "Eredivisie"), "B1": ("Belgium", "Pro League"),
    "P1": ("Portugal", "Primeira Liga"), "T1": ("Turkey", "Süper Lig"),
    "G1": ("Greece", "Super League"),
}
FD_EXTRA_LEAGUES = {
    "ARG": ("Argentina", "Liga Profesional"), "AUT": ("Austria", "Bundesliga"),
    "BRA": ("Brazil", "Serie A"), "CHN": ("China", "Super League"),
    "DNK": ("Denmark", "Superliga"), "FIN": ("Finland", "Veikkausliiga"),
    "IRL": ("Ireland", "Premier Division"), "JPN": ("Japan", "J1 League"),
    "MEX": ("Mexico", "Liga MX"), "NOR": ("Norway", "Eliteserien"),
    "POL": ("Poland", "Ekstraklasa"), "ROU": ("Romania", "Liga 1"),
    "RUS": ("Russia", "Premier League"), "SWE": ("Sweden", "Allsvenskan"),
    "SWZ": ("Switzerland", "Super League"), "USA": ("USA", "MLS"),
}

FD_ODDS_MAP = {
    "B365H": "b365_h", "B365D": "b365_d", "B365A": "b365_a",
    "B365CH": "b365c_h", "B365CD": "b365c_d", "B365CA": "b365c_a",
    "PSH": "ps_h", "PSD": "ps_d", "PSA": "ps_a",
    "PSCH": "psc_h", "PSCD": "psc_d", "PSCA": "psc_a",
    "AvgH": "avg_h", "AvgD": "avg_d", "AvgA": "avg_a",
    "AvgCH": "avgc_h", "AvgCD": "avgc_d", "AvgCA": "avgc_a",
    "MaxCH": "maxc_h", "MaxCD": "maxc_d", "MaxCA": "maxc_a",
    "P>2.5": "ps_o25", "P<2.5": "ps_u25", "PC>2.5": "psc_o25", "PC<2.5": "psc_u25",
    "Avg>2.5": "avg_o25", "Avg<2.5": "avg_u25", "AvgC>2.5": "avgc_o25", "AvgC<2.5": "avgc_u25",
    "AHh": "ah_line", "PAHH": "ps_ahh", "PAHA": "ps_aha", "AvgAHH": "avg_ahh", "AvgAHA": "avg_aha",
    "AHCh": "ahc_line", "BFECH": "bfec_h", "BFECD": "bfec_d", "BFECA": "bfec_a", "BFEC>2.5": "bfec_o25", "BFEC<2.5": "bfec_u25", "BFECAHH": "bfec_ahh", "BFECAHA": "bfec_aha", "PCAHH": "psc_ahh", "PCAHA": "psc_aha", "AvgCAHH": "avgc_ahh", "AvgCAHA": "avgc_aha",
}

CLUBELO_BASE = "http://api.clubelo.com"
CLUBELO_KEEP_DAYS = 120

FDORG_BASE = "https://api.football-data.org/v4"
FDORG_KEY_ENV = "FOOTBALL_DATA_ORG_KEY"
FDORG_COMPETITIONS = {
    "CL": ("UCL", "Europe", "UEFA Champions League"),
    "WC": ("WC", "World", "FIFA World Cup"),
    "EC": ("EURO", "Europe", "UEFA European Championship"),
}

EL_API_V2 = "https://api-live.euroleague.net/v2"
EL_COMPETITIONS = {"E": "EuroLeague", "U": "EuroCup"}
EL_SEASONS = [2024, 2025, 2026]
EL_CURRENT_SEASON = 2026
EL_BOX_DELAY_S = 1.5

MIN_TEAM_MATCHES = 8

SOURCES = [
    dict(id="fd_couk", name="football-data.co.uk", sport="Ποδόσφαιρο", status="Ενεργή",
         access="Δωρεάν CSV, χωρίς κλειδί", reliability="Υψηλή",
         provides="Αποτελέσματα, ημίχρονο, σουτ, εστία, κόρνερ, κάρτες, φάουλ, ιστορικές αποδόσεις",
         notes="Ενημέρωση λίγες μέρες μετά από κάθε αγωνιστική. Pre-closing ≠ opening."),
    dict(id="clubelo", name="ClubElo", sport="Ποδόσφαιρο", status="Ενεργή",
         access="Δωρεάν CSV API, χωρίς κλειδί", reliability="Υψηλή",
         provides="Ημερήσια Elo για ευρωπαϊκούς συλλόγους",
         notes="Τα ονόματα ομάδων διαφέρουν από το football-data — αντιστοίχιση στο Στάδιο 2."),
    dict(id="fd_org", name="football-data.org", sport="Ποδόσφαιρο", status="Προαιρετική (κλειδί)",
         access="Δωρεάν κλειδί, 10 αιτ./λεπτό, προσωπική χρήση", reliability="Υψηλή",
         provides="Πρόγραμμα/σκορ Champions League, Μουντιάλ, Euro",
         notes="Χωρίς στατιστικά αγώνα. Χωρίς κλειδί η πηγή απλώς παραλείπεται."),
    dict(id="euroleague", name="EuroLeague API (+ euroleague-api)", sport="Μπάσκετ", status="Ενεργή",
         access="Δημόσιο API, χωρίς κλειδί", reliability="Υψηλή (επίσημη πηγή)",
         provides="Πρόγραμμα, αποτελέσματα, box scores παικτών EuroLeague/EuroCup",
         notes="Δεν βρέθηκαν δημοσιευμένοι όροι για το API· χρήση με throttling."),
    dict(id="understat", name="Understat", sport="Ποδόσφαιρο", status="Απενεργοποιημένη",
         access="Δημόσιες σελίδες, χωρίς επίσημο API", reliability="Μέτρια-Υψηλή",
         provides="xG/xGA, shots, xA (Big-5 + RFPL)",
         notes="Ενεργοποίηση μόνο αφού ελεγχθούν οι όροι χρήσης."),
    dict(id="fbref", name="FBref", sport="Ποδόσφαιρο", status="Δεν χρησιμοποιείται",
         access="Website", reliability="—",
         provides="Μόνο βασικά/ιστορικά στατιστικά από 20/1/2026",
         notes="Χωρίς xG· μπλοκάρει αυτόματη πρόσβαση."),
    dict(id="esake", name="esake.gr", sport="Μπάσκετ", status="Δεν χρησιμοποιείται (ακόμα)",
         access="Μόνο HTML", reliability="—",
         provides="Basket League: αποτελέσματα, box scores",
         notes="Χωρίς API· όροι χρήσης μη επαληθευμένοι."),
]

STATIC_COVERAGE = [
    ("Ποδόσφαιρο", "UEFA Champions League", "Περιορισμένη", "Πρόγραμμα/σκορ (football-data.org) + Elo. Χωρίς στατιστικά αγώνα."),
    ("Ποδόσφαιρο", "Europa / Conference League", "Μη καλυπτόμενη", "Δεν βρέθηκε δωρεάν πηγή προγράμματος. Μόνο Elo ομάδων."),
    ("Ποδόσφαιρο", "Εθνικά κύπελλα", "Μη καλυπτόμενη", "Δεν βρέθηκε δωρεάν, νόμιμη πηγή με συστηματική κάλυψη."),
    ("Ποδόσφαιρο", "Εθνικές ομάδες (Μουντιάλ, Euro)", "Περιορισμένη", "Πρόγραμμα/σκορ μέσω football-data.org."),
    ("Ποδόσφαιρο", "xG / xGA", "Απενεργοποιημένη", "Understat — μετά από έλεγχο όρων."),
    ("Ποδόσφαιρο", "Στατιστικά παικτών", "Μη καλυπτόμενη", "Καμία νόμιμη δωρεάν πηγή για φάουλ/τάκλιν/κάρτες ανά παίκτη."),
    ("Ποδόσφαιρο", "Τραυματισμοί / απουσίες", "Μη καλυπτόμενη", "Καμία αξιόπιστη δωρεάν πηγή — δεν επινοούνται."),
    ("Μπάσκετ", "Ελληνική Basket League", "Μη καλυπτόμενη (προς το παρόν)", "Χωρίς API· HTML esake.gr, όροι μη επαληθευμένοι."),
    ("Μπάσκετ", "ACB, BSL, LBA, ABA, BCL", "Μη καλυπτόμενη", "Καμία ελεγμένη δωρεάν πηγή box scores."),
    ("Μπάσκετ", "Διαθεσιμότητα παικτών", "Έμμεση", "Μόνο DNP/λεπτά από box scores, όχι ανακοινώσεις τραυματισμών."),
]
