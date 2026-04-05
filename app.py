"""
IPL Match Winner Predictor — Flask API  (v2)
34-feature Random Forest using ALL columns from matches.csv + deliveries.csv.

FEATURE SET (34 total)
======================
Team batting (4 x 2 = 8):
  1.  team1_avg_bat_sr          — avg strike rate of squad
  2.  team1_avg_bat_avg          — avg batting average
  3.  team1_avg_sixes_pm         — avg sixes per match
  4.  team1_avg_fours_pm         — avg fours per match
  5-8. same for team2

Team bowling (4 x 2 = 8):
  9.  team1_avg_bowl_economy
  10. team1_avg_bowl_avg
  11. team1_avg_wickets_pm       — wickets per match
  12. team1_avg_bowl_sr          — balls per wicket
  13-16. same for team2

Differential (4):
  17. bat_sr_diff    (team1 − team2)
  18. bat_avg_diff   (team1 − team2)
  19. bowl_econ_diff (team2 − team1, positive = team1 cheaper)
  20. wickets_diff   (team1 − team2)

Match context from matches.csv (8):
  21. h2h_win_rate   — team1 historical win rate vs team2
  22. h2h_matches    — total H2H matches played
  23. venue_win_rate — team1 win rate at this venue
  24. city_win_rate  — team1 win rate in this city
  25. toss_advantage — 1 if team1 won the toss
  26. batting_first  — 1 if team1 bats first
  27. match_type_enc — League=0 / Eliminator=0.5 / Qualifier=0.75 / Final=1
  28. toss_bat_inter — toss_advantage × batting_first

Player quality (6):
  29. team1_star_count  — players with bat_sr>130 OR bowl_econ<7
  30. team2_star_count
  31. team1_allrounders — bat_sr>100 AND bowl_econ<8.5
  32. team2_allrounders
  33. team1_pom_count   — squad's historical Player-of-Match tally
  34. team2_pom_count
"""
import os
from collections import defaultdict
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MATCHES_CSV    = os.path.join(BASE_DIR, 'matches.csv')
DELIVERIES_CSV = os.path.join(BASE_DIR, 'deliveries.csv')

DATA = {}   # filled once at startup

# ─── CSV Parser ───────────────────────────────────────────────────────────────
def parse_csv(path):
    with open(path, encoding='utf-8') as f:
        raw = f.read().splitlines()
    headers = _split_line(raw[0])
    rows = []
    for line in raw[1:]:
        if not line.strip():
            continue
        vals = _split_line(line)
        if len(vals) < len(headers):
            vals += [''] * (len(headers) - len(vals))
        rows.append(dict(zip(headers, vals)))
    return rows

def _split_line(line):
    res, cur, inq = [], '', False
    for ch in line:
        if ch == '"':
            inq = not inq
        elif ch == ',' and not inq:
            res.append(cur.strip().strip('"'))
            cur = ''
        else:
            cur += ch
    res.append(cur.strip().strip('"'))
    return res

def _int(v, default=0):
    try: return int(v or 0)
    except: return default

def _float(v, default=0.0):
    try: return float(v or 0)
    except: return default

# ─── Data + Feature Engineering ───────────────────────────────────────────────
def load_data():
    global DATA

    print("📂 Loading matches.csv …", flush=True)
    matches = parse_csv(MATCHES_CSV)

    print("📂 Loading deliveries.csv … (~30 s)", flush=True)
    deliveries = parse_csv(DELIVERIES_CSV)

    # ── Per-player stats from deliveries ──────────────────────────────────────
    # deliveries columns used:
    #   batter, bowler, non_striker, batting_team, bowling_team
    #   batsman_runs, extra_runs, total_runs, extras_type
    #   is_wicket, player_dismissed, dismissal_kind
    #   match_id, inning, over, ball

    NO_BALL_WIDE  = {'wides', 'noballs'}
    WICKET_EXCLUDE = {'run out', 'retired hurt', 'obstructing the field'}

    # per-player accumulators
    p_bat_runs    = defaultdict(int)
    p_bat_balls   = defaultdict(int)   # legal (not wide)
    p_bat_outs    = defaultdict(int)
    p_bat_fours   = defaultdict(int)
    p_bat_sixes   = defaultdict(int)
    p_bat_matches = defaultdict(set)   # set of match_ids

    p_bowl_balls  = defaultdict(int)   # legal (not wide/noball)
    p_bowl_runs   = defaultdict(int)
    p_bowl_wkts   = defaultdict(int)
    p_bowl_matches = defaultdict(set)

    # match-level players (for training feature computation)
    match_batting_players  = defaultdict(lambda: defaultdict(set))  # [mid][team] = {players}
    match_bowling_players  = defaultdict(lambda: defaultdict(set))

    print("  → Scanning deliveries …", flush=True)
    for d in deliveries:
        mid           = d.get('match_id', '').strip()
        bt            = d.get('batting_team', '').strip()
        bwt           = d.get('bowling_team', '').strip()
        batter        = (d.get('batter') or d.get('batsman') or '').strip()
        bowler        = d.get('bowler', '').strip()
        extras_type   = d.get('extras_type', '').strip()
        bat_r         = _int(d.get('batsman_runs'))
        tot_r         = _int(d.get('total_runs'))
        is_wkt        = _int(d.get('is_wicket'))
        dismissed     = d.get('player_dismissed', '').strip()
        dismissal     = d.get('dismissal_kind', '').strip()

        is_wide   = extras_type == 'wides'
        is_noball = extras_type == 'noballs'

        # ── batting ──
        if batter and bt:
            p_bat_runs[batter]  += bat_r
            p_bat_matches[batter].add(mid)
            match_batting_players[mid][bt].add(batter)
            if not is_wide:
                p_bat_balls[batter] += 1
            if bat_r == 4:
                p_bat_fours[batter] += 1
            elif bat_r == 6:
                p_bat_sixes[batter] += 1
            if is_wkt and dismissed == batter and dismissal not in WICKET_EXCLUDE:
                p_bat_outs[batter] += 1

        # ── bowling ──
        if bowler and bwt:
            p_bowl_matches[bowler].add(mid)
            match_bowling_players[mid][bwt].add(bowler)
            if not is_wide and not is_noball:
                p_bowl_balls[bowler] += 1
            if not is_noball:                      # runs charged to bowler
                p_bowl_runs[bowler] += tot_r
            if is_wkt and dismissal not in WICKET_EXCLUDE:
                p_bowl_wkts[bowler] += 1

    print("  → Computing per-player stats …", flush=True)

    ALL_PLAYERS = sorted(set(p_bat_matches.keys()) | set(p_bowl_matches.keys()))

    STATS = {}   # player → dict of all stats
    for p in ALL_PLAYERS:
        bb = p_bat_balls[p]
        br = p_bat_runs[p]
        bo = p_bat_outs[p]
        bat_sr  = (br / bb * 100) if bb >= 10 else 120.0
        bat_avg = (br / bo)        if bo >=  1 else (br if br > 0 else 30.0)
        bat_m   = len(p_bat_matches[p])
        sixes_pm = p_bat_sixes[p] / max(bat_m, 1)
        fours_pm = p_bat_fours[p] / max(bat_m, 1)

        blb = p_bowl_balls[p]
        blr = p_bowl_runs[p]
        blw = p_bowl_wkts[p]
        bl_m = len(p_bowl_matches[p])
        overs = blb / 6
        bowl_econ  = (blr / overs)  if overs >= 2  else 8.5
        bowl_avg   = (blr / blw)    if blw >= 1    else 30.0
        bowl_sr    = (blb / blw)    if blw >= 1    else 30.0
        wkts_pm    = blw / max(bl_m, 1)

        STATS[p] = {
            'bat_sr':    bat_sr,
            'bat_avg':   bat_avg,
            'sixes_pm':  sixes_pm,
            'fours_pm':  fours_pm,
            'bowl_econ': bowl_econ,
            'bowl_avg':  bowl_avg,
            'wkts_pm':   wkts_pm,
            'bowl_sr':   bowl_sr,
            'bat_m':     bat_m,
            'bl_m':      bl_m,
        }

    # ── Player-of-Match counts from matches.csv ────────────────────────────────
    pom_count = defaultdict(int)
    for m in matches:
        pom = m.get('player_of_match', '').strip()
        if pom:
            pom_count[pom] += 1

    # ── Head-to-Head + Venue + City win rates ─────────────────────────────────
    print("  → Building match-level stats …", flush=True)
    h2h         = defaultdict(lambda: defaultdict(int))
    venue_wins  = defaultdict(lambda: defaultdict(int))
    venue_total = defaultdict(lambda: defaultdict(int))
    city_wins   = defaultdict(lambda: defaultdict(int))
    city_total  = defaultdict(lambda: defaultdict(int))

    for m in matches:
        t1, t2 = m.get('team1','').strip(), m.get('team2','').strip()
        w   = m.get('winner','').strip()
        v   = m.get('venue','').strip()
        city = m.get('city','').strip()
        res = m.get('result','').strip()
        if res in ('no result','tie') or not w or not t1 or not t2:
            continue
        h2h[t1][t2] += (1 if w==t1 else 0)
        h2h[t2][t1] += (1 if w==t2 else 0)
        if v:
            venue_wins[t1][v]  += (1 if w==t1 else 0)
            venue_wins[t2][v]  += (1 if w==t2 else 0)
            venue_total[t1][v] += 1
            venue_total[t2][v] += 1
        if city:
            city_wins[t1][city]  += (1 if w==t1 else 0)
            city_wins[t2][city]  += (1 if w==t2 else 0)
            city_total[t1][city] += 1
            city_total[t2][city] += 1

    # ── Match-type encoder (from match_type column) ────────────────────────────
    MTYPE_ENC = {
        'league':     0.0,
        'eliminator': 0.5,
        'qualifier':  0.75,
        'qualifier 1':0.75, 'qualifier 2':0.75,
        'semi final': 0.85,
        'final':      1.0,
    }
    def encode_mtype(s):
        return MTYPE_ENC.get(s.lower().strip(), 0.0)

    # ── Build training dataset ─────────────────────────────────────────────────
    print("🤖 Building 34-feature training dataset …", flush=True)
    X, y = [], []

    for m in matches:
        t1  = m.get('team1','').strip()
        t2  = m.get('team2','').strip()
        w   = m.get('winner','').strip()
        v   = m.get('venue','').strip()
        city= m.get('city','').strip()
        res = m.get('result','').strip()
        mid = m.get('id','').strip()
        toss_w = m.get('toss_winner','').strip()
        toss_d = m.get('toss_decision','').strip()
        mtype  = m.get('match_type','').strip()

        if res in ('no result','tie') or not w or w not in (t1,t2):
            continue

        label = 1 if w == t1 else 0

        # batting first
        bats_first = toss_w if toss_d=='bat' else (t2 if toss_w==t1 else t1)
        t1_bats_first = 1 if bats_first==t1 else 0
        toss_adv      = 1 if toss_w==t1 else 0

        # H2H
        wins1, wins2 = h2h[t1][t2], h2h[t2][t1]
        total_h2h = wins1 + wins2
        h2h_rate  = wins1/total_h2h if total_h2h>0 else 0.5

        # venue
        vt1 = venue_total[t1].get(v,0)
        vw1 = venue_wins[t1].get(v,0)
        venue_rate = vw1/vt1 if vt1>0 else 0.5

        # city
        ct1 = city_total[t1].get(city,0)
        cw1 = city_wins[t1].get(city,0)
        city_rate = cw1/ct1 if ct1>0 else 0.5

        # players in THIS match
        t1_bat_p = list(match_batting_players[mid].get(t1, set()))
        t1_bow_p = list(match_bowling_players[mid].get(t1, set()))
        t2_bat_p = list(match_batting_players[mid].get(t2, set()))
        t2_bow_p = list(match_bowling_players[mid].get(t2, set()))
        t1_all   = list(set(t1_bat_p) | set(t1_bow_p))
        t2_all   = list(set(t2_bat_p) | set(t2_bow_p))

        if not t1_all or not t2_all:
            continue

        f1 = _squad_features(t1_all, STATS, pom_count)
        f2 = _squad_features(t2_all, STATS, pom_count)

        row = _build_row(f1, f2, h2h_rate, total_h2h,
                         venue_rate, city_rate,
                         toss_adv, t1_bats_first,
                         encode_mtype(mtype))
        X.append(row)
        y.append(label)

    print(f"📊 Training samples: {len(X)}  |  Features: {len(X[0]) if X else 0}", flush=True)

    # ── Train models ───────────────────────────────────────────────────────────
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    import numpy as np

    Xa = np.array(X, dtype=float)
    ya = np.array(y, dtype=int)

    # Handle NaN/Inf
    Xa = np.nan_to_num(Xa, nan=0.0, posinf=0.0, neginf=0.0)

    print("  → Training Random Forest (150 trees, 34 features) …", flush=True)
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=3,
        max_features='sqrt', random_state=42, n_jobs=-1
    )
    rf.fit(Xa, ya)
    print("  → Running 3-fold cross-validation …", flush=True)
    # Use a lighter RF for CV to keep startup fast
    from sklearn.ensemble import RandomForestClassifier as RFC
    rf_cv = RFC(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    cv = cross_val_score(rf_cv, Xa, ya, cv=3, scoring='accuracy', n_jobs=-1)
    acc = round(float(cv.mean())*100, 1)
    ensemble = rf   # full model for predictions
    print(f"✅ Random Forest Accuracy: {acc}%", flush=True)

    # teams / venues lists
    teams  = sorted(set(m['team1'] for m in matches if m.get('team1')) |
                    set(m['team2'] for m in matches if m.get('team2')))
    venues = sorted(set(m['venue'] for m in matches if m.get('venue')))
    cities = sorted(set(m['city']  for m in matches if m.get('city')))

    DATA.update({
        'model':        ensemble,
        'model_accuracy': acc,
        'teams':        teams,
        'venues':       venues,
        'cities':       cities,
        'all_players':  ALL_PLAYERS,      # ← ALL players, not filtered by team
        'stats':        STATS,
        'pom_count':    dict(pom_count),
        'h2h':          {k: dict(v) for k,v in h2h.items()},
        'venue_wins':   {k: dict(v) for k,v in venue_wins.items()},
        'venue_total':  {k: dict(v) for k,v in venue_total.items()},
        'city_wins':    {k: dict(v) for k,v in city_wins.items()},
        'city_total':   {k: dict(v) for k,v in city_total.items()},
        'encode_mtype': encode_mtype,
        'feature_count': len(X[0]) if X else 34,
    })
    print("🚀 Server ready!", flush=True)


# ── Squad feature aggregation ──────────────────────────────────────────────────
def _squad_features(players, STATS, pom_count):
    """Return a dict of aggregated stats for a list of players."""
    bat_sr_vals, bat_avg_vals = [], []
    sixes_pm_vals, fours_pm_vals = [], []
    bowl_econ_vals, bowl_avg_vals = [], []
    wkts_pm_vals, bowl_sr_vals = [], []
    star_count = 0
    allrounder_count = 0
    pom_total = 0

    for p in players:
        s = STATS.get(p)
        if not s:
            continue
        bat_sr_vals.append(s['bat_sr'])
        bat_avg_vals.append(s['bat_avg'])
        sixes_pm_vals.append(s['sixes_pm'])
        fours_pm_vals.append(s['fours_pm'])
        bowl_econ_vals.append(s['bowl_econ'])
        bowl_avg_vals.append(s['bowl_avg'])
        wkts_pm_vals.append(s['wkts_pm'])
        bowl_sr_vals.append(s['bowl_sr'])
        pom_total += pom_count.get(p, 0)
        if s['bat_sr'] > 130 or s['bowl_econ'] < 7.0:
            star_count += 1
        if s['bat_sr'] > 100 and s['bowl_econ'] < 8.5 and s['bat_m'] >= 5 and s['bl_m'] >= 5:
            allrounder_count += 1

    def avg(lst, default):
        return sum(lst)/len(lst) if lst else default

    return {
        'bat_sr':    avg(bat_sr_vals,   120.0),
        'bat_avg':   avg(bat_avg_vals,  25.0),
        'sixes_pm':  avg(sixes_pm_vals, 0.5),
        'fours_pm':  avg(fours_pm_vals, 1.5),
        'bowl_econ': avg(bowl_econ_vals, 8.5),
        'bowl_avg':  avg(bowl_avg_vals, 30.0),
        'wkts_pm':   avg(wkts_pm_vals,  0.3),
        'bowl_sr':   avg(bowl_sr_vals,  25.0),
        'stars':     star_count,
        'allrounders': allrounder_count,
        'pom':       pom_total,
    }


def _build_row(f1, f2, h2h_rate, h2h_matches, venue_rate, city_rate,
               toss_adv, t1_bats_first, mtype_enc):
    """Assemble the 34-element feature vector."""
    # [1-4]  team1 batting
    # [5-8]  team2 batting
    # [9-12] team1 bowling
    # [13-16]team2 bowling
    # [17-20]differentials
    # [21-28]match context
    # [29-34]player quality
    return [
        # team1 batting (4)
        f1['bat_sr'], f1['bat_avg'], f1['sixes_pm'], f1['fours_pm'],
        # team2 batting (4)
        f2['bat_sr'], f2['bat_avg'], f2['sixes_pm'], f2['fours_pm'],
        # team1 bowling (4)
        f1['bowl_econ'], f1['bowl_avg'], f1['wkts_pm'], f1['bowl_sr'],
        # team2 bowling (4)
        f2['bowl_econ'], f2['bowl_avg'], f2['wkts_pm'], f2['bowl_sr'],
        # differentials (4)
        f1['bat_sr']    - f2['bat_sr'],
        f1['bat_avg']   - f2['bat_avg'],
        f2['bowl_econ'] - f1['bowl_econ'],   # positive = team1 bowlers cheaper
        f1['wkts_pm']   - f2['wkts_pm'],
        # match context (8)
        h2h_rate,
        min(h2h_matches, 50) / 50,           # normalise to [0,1]
        venue_rate,
        city_rate,
        toss_adv,
        t1_bats_first,
        mtype_enc,
        toss_adv * t1_bats_first,            # interaction
        # player quality (6)
        f1['stars'], f2['stars'],
        f1['allrounders'], f2['allrounders'],
        f1['pom'], f2['pom'],
    ]


# ─── Prediction helper ────────────────────────────────────────────────────────
def _predict_features(team1, team2, players1, players2, venue, toss_winner, toss_decision):
    STATS      = DATA['stats']
    pom_count  = DATA['pom_count']
    h2h        = DATA['h2h']
    venue_wins = DATA['venue_wins']
    venue_total= DATA['venue_total']
    city_wins  = DATA['city_wins']
    city_total = DATA['city_total']

    f1 = _squad_features(players1, STATS, pom_count)
    f2 = _squad_features(players2, STATS, pom_count)

    wins1 = h2h.get(team1,{}).get(team2,0)
    wins2 = h2h.get(team2,{}).get(team1,0)
    total_h2h = wins1 + wins2
    h2h_rate  = wins1/total_h2h if total_h2h>0 else 0.5

    vt  = venue_total.get(team1,{}).get(venue,0)
    vw  = venue_wins.get(team1,{}).get(venue,0)
    venue_rate = vw/vt if vt>0 else 0.5

    # city: derive from venue name (first part before comma)
    city = venue.split(',')[0].strip() if venue else ''
    ct  = city_total.get(team1,{}).get(city,0)
    cw  = city_wins.get(team1,{}).get(city,0)
    city_rate  = cw/ct if ct>0 else venue_rate

    toss_adv      = 1 if toss_winner==team1 else 0
    bats_first    = toss_winner if toss_decision=='bat' else (team2 if toss_winner==team1 else team1)
    t1_bats_first = 1 if bats_first==team1 else 0

    row = _build_row(f1, f2, h2h_rate, total_h2h,
                     venue_rate, city_rate,
                     toss_adv, t1_bats_first,
                     0.0)   # live match → league assumed

    meta = {
        # batting
        'team1_bat_sr':    round(f1['bat_sr'],  1),
        'team1_bat_avg':   round(f1['bat_avg'], 1),
        'team1_sixes_pm':  round(f1['sixes_pm'],2),
        'team1_fours_pm':  round(f1['fours_pm'],2),
        'team1_bowl_econ': round(f1['bowl_econ'],2),
        'team1_bowl_avg':  round(f1['bowl_avg'], 1),
        'team1_wkts_pm':   round(f1['wkts_pm'],  2),
        'team1_stars':     f1['stars'],
        'team1_allrounders': f1['allrounders'],
        'team1_pom':       f1['pom'],
        # team2
        'team2_bat_sr':    round(f2['bat_sr'],  1),
        'team2_bat_avg':   round(f2['bat_avg'], 1),
        'team2_sixes_pm':  round(f2['sixes_pm'],2),
        'team2_fours_pm':  round(f2['fours_pm'],2),
        'team2_bowl_econ': round(f2['bowl_econ'],2),
        'team2_bowl_avg':  round(f2['bowl_avg'], 1),
        'team2_wkts_pm':   round(f2['wkts_pm'],  2),
        'team2_stars':     f2['stars'],
        'team2_allrounders': f2['allrounders'],
        'team2_pom':       f2['pom'],
        # context
        'h2h_win_rate':  round(h2h_rate*100, 1),
        'h2h_record':    f"{wins1}W – {wins2}L",
        'venue_win_rate':round(venue_rate*100,1),
        'toss_winner':   toss_winner,
        'toss_decision': toss_decision,
        'batting_first': bats_first,
    }
    return row, meta


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'predictor.html')

@app.route('/api/init')
def api_init():
    return jsonify({
        'teams':        DATA['teams'],
        'venues':       DATA['venues'],
        'allPlayers':   DATA['all_players'],   # ALL players — no team filter
        'modelAccuracy':DATA['model_accuracy'],
        'featureCount': DATA['feature_count'],
    })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    import numpy as np
    body     = request.get_json(force=True)
    team1    = body.get('team1','')
    team2    = body.get('team2','')
    players1 = body.get('team1_players',[])
    players2 = body.get('team2_players',[])
    venue    = body.get('venue','')
    toss_w   = body.get('toss_winner', team1)
    toss_d   = body.get('toss_decision','bat')

    if not team1 or not team2:
        return jsonify({'error':'team1 and team2 required'}), 400
    if len(players1)<1 or len(players2)<1:
        return jsonify({'error':'Select at least 1 player per team'}), 400

    feats, meta = _predict_features(team1, team2, players1, players2,
                                     venue, toss_w, toss_d)
    Xp = np.nan_to_num(np.array([feats], dtype=float), nan=0.0)

    model  = DATA['model']
    proba  = model.predict_proba(Xp)[0]
    classes= list(model.classes_)
    idx1   = classes.index(1) if 1 in classes else 0
    p1     = float(proba[idx1])
    p2     = 1.0 - p1

    return jsonify({
        'winner':       team1 if p1>p2 else team2,
        'confidence':   round(max(p1,p2)*100, 1),
        'team1_prob':   round(p1*100, 1),
        'team2_prob':   round(p2*100, 1),
        'meta':         meta,
        'model_accuracy': DATA['model_accuracy'],
        'feature_count':  DATA['feature_count'],
    })

@app.route('/api/player_stats/<path:player>')
def api_player_stats(player):
    s = DATA['stats'].get(player)
    if not s:
        return jsonify({'error':'unknown player'}), 404
    return jsonify({**s, 'pom': DATA['pom_count'].get(player,0)})

if __name__ == '__main__':
    load_data()
    app.run(port=5000, debug=False)
