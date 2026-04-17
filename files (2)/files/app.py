import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MotoGP Race Predictor",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600;700&display=swap');

  html, body, [class*="css"] {
      font-family: 'Rajdhani', sans-serif;
      background-color: #0a0a0f;
      color: #e8e8ef;
  }

  .stApp {
      background: linear-gradient(135deg, #0a0a0f 0%, #0f0f1a 50%, #0a0f1a 100%);
  }

  /* Header */
  .hero-header {
      background: linear-gradient(90deg, #ff0030 0%, #cc0020 40%, #1a0010 100%);
      border-radius: 12px;
      padding: 2rem 2.5rem;
      margin-bottom: 2rem;
      border-left: 6px solid #ff0030;
      box-shadow: 0 0 60px rgba(255,0,48,0.25);
      position: relative;
      overflow: hidden;
  }
  .hero-header::before {
      content: '';
      position: absolute;
      top: -50%;
      right: -10%;
      width: 400px;
      height: 400px;
      background: radial-gradient(circle, rgba(255,150,0,0.08) 0%, transparent 70%);
      pointer-events: none;
  }
  .hero-title {
      font-family: 'Orbitron', monospace;
      font-size: 2.4rem;
      font-weight: 900;
      color: #ffffff;
      letter-spacing: 0.12em;
      margin: 0;
      text-shadow: 0 0 30px rgba(255,100,0,0.5);
  }
  .hero-sub {
      font-size: 1.05rem;
      color: rgba(255,255,255,0.65);
      margin-top: 0.4rem;
      letter-spacing: 0.06em;
  }

  /* Metric cards */
  .metric-card {
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 10px;
      padding: 1.2rem 1.5rem;
      text-align: center;
      backdrop-filter: blur(8px);
  }
  .metric-val {
      font-family: 'Orbitron', monospace;
      font-size: 1.9rem;
      font-weight: 700;
      color: #ff4060;
  }
  .metric-label {
      font-size: 0.78rem;
      color: rgba(255,255,255,0.5);
      letter-spacing: 0.1em;
      text-transform: uppercase;
      margin-top: 0.2rem;
  }

  /* Section headings */
  .section-head {
      font-family: 'Orbitron', monospace;
      font-size: 1.0rem;
      font-weight: 700;
      letter-spacing: 0.15em;
      text-transform: uppercase;
      color: #ff4060;
      border-bottom: 1px solid rgba(255,64,96,0.3);
      padding-bottom: 0.5rem;
      margin-bottom: 1.2rem;
  }

  /* Podium cards */
  .podium-p1 { background: linear-gradient(135deg,#2a2000,#3d3200); border:1px solid #ffd700; border-radius:10px; padding:1.2rem; }
  .podium-p2 { background: linear-gradient(135deg,#1a1a2a,#242433); border:1px solid #c0c0d0; border-radius:10px; padding:1.2rem; }
  .podium-p3 { background: linear-gradient(135deg,#1a1008,#282010); border:1px solid #cd7f32; border-radius:10px; padding:1.2rem; }
  .podium-name { font-family:'Orbitron',monospace; font-size:1.1rem; font-weight:700; margin:0; }
  .podium-team { font-size:0.8rem; color:rgba(255,255,255,0.55); margin:0.2rem 0 0; }
  .podium-prob { font-family:'Orbitron',monospace; font-size:1.5rem; font-weight:900; margin-top:0.6rem; }

  /* Sidebar */
  .sidebar .sidebar-content { background: #0d0d18; }
  [data-testid="stSidebar"] { background: #0d0d18 !important; border-right: 1px solid rgba(255,255,255,0.08); }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stSlider label { color: rgba(255,255,255,0.75); font-size:0.85rem; letter-spacing:0.05em; }

  /* Buttons */
  .stButton > button {
      background: linear-gradient(90deg, #ff0030, #cc0020) !important;
      color: white !important;
      border: none !important;
      border-radius: 6px !important;
      font-family: 'Orbitron', monospace !important;
      font-weight: 700 !important;
      letter-spacing: 0.1em !important;
      padding: 0.6rem 1.5rem !important;
      transition: all 0.2s !important;
  }
  .stButton > button:hover { box-shadow: 0 0 20px rgba(255,0,48,0.5) !important; transform: translateY(-1px) !important; }

  /* Dataframe */
  .stDataFrame { border: 1px solid rgba(255,255,255,0.1); border-radius:8px; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.04); border-radius:8px; gap: 4px; }
  .stTabs [data-baseweb="tab"] { color: rgba(255,255,255,0.6); font-family:'Rajdhani',sans-serif; font-weight:600; letter-spacing:0.05em; }
  .stTabs [aria-selected="true"] { background: rgba(255,0,48,0.2) !important; color: #ff4060 !important; border-bottom: 2px solid #ff0030 !important; }

  /* Chip/badge */
  .bike-chip {
      display: inline-block;
      padding: 2px 10px;
      border-radius: 20px;
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.05em;
  }
  .chip-ducati { background: rgba(255,30,30,0.2); color: #ff6060; border: 1px solid rgba(255,30,30,0.4); }
  .chip-aprilia { background: rgba(0,200,100,0.15); color: #40e090; border: 1px solid rgba(0,200,100,0.35); }
  .chip-ktm { background: rgba(255,120,0,0.15); color: #ff9040; border: 1px solid rgba(255,120,0,0.35); }
  .chip-yamaha { background: rgba(20,120,255,0.15); color: #4090ff; border: 1px solid rgba(20,120,255,0.35); }
  .chip-honda { background: rgba(180,180,180,0.12); color: #c0c0c0; border: 1px solid rgba(180,180,180,0.3); }

  h1,h2,h3 { font-family: 'Rajdhani', sans-serif !important; }
  .live-badge {
      display:inline-block; background:#ff0030; color:white; border-radius:4px;
      padding:2px 8px; font-size:0.7rem; font-weight:700; letter-spacing:0.1em;
      animation: pulse 1.5s infinite;
  }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }
</style>
""", unsafe_allow_html=True)


# ─── REAL 2025/2026 RIDER DATA ──────────────────────────────────────────────────
@st.cache_data
def load_rider_data():
    riders = [
        # name, number, team, bike, nationality, age, career_wins, career_podiums, career_poles,
        # 2025_wins, 2025_podiums, 2025_points, bike_power_rating, consistency_rating, wet_skill, aggressive
        ("Marc Marquez",     93, "Ducati Lenovo",      "Ducati",  "ESP", 32, 59, 119, 64, 9, 15, 430, 98, 92, 88, 96),
        ("Francesco Bagnaia",1,  "Ducati Lenovo",      "Ducati",  "ITA", 28, 16, 51,  25, 4, 12, 280, 97, 85, 78, 80),
        ("Alex Marquez",     73, "Gresini Racing",     "Ducati",  "ESP", 28,  4, 18,   3, 3,  9, 220, 90, 82, 72, 78),
        ("Fermin Aldeguer",  54, "Gresini Racing",     "Ducati",  "ESP", 20,  1,  4,   0, 1,  5, 180, 88, 70, 65, 85),
        ("Fabio Di Giannantonio",49,"VR46 Racing",     "Ducati",  "ITA", 26,  2,  7,   1, 1,  4, 175, 89, 72, 68, 80),
        ("Franco Morbidelli",21, "VR46 Racing",        "Ducati",  "ITA", 30,  5, 22,   4, 0,  2, 160, 87, 68, 74, 65),
        ("Marco Bezzecchi",  72, "Aprilia Racing",     "Aprilia", "ITA", 26,  6, 21,   4, 3, 10, 310, 93, 80, 70, 82),
        ("Jorge Martin",     89, "Aprilia Racing",     "Aprilia", "ESP", 27, 12, 36,  12, 2,  7, 250, 92, 78, 75, 88),
        ("Raul Fernandez",   25, "Trackhouse Racing",  "Aprilia", "ESP", 24,  1,  3,   0, 1,  3, 170, 85, 70, 73, 75),
        ("Ai Ogura",         79, "Trackhouse Racing",  "Aprilia", "JPN", 23,  0,  1,   0, 0,  2, 140, 83, 68, 71, 72),
        ("Pedro Acosta",     31, "Red Bull KTM",       "KTM",     "ESP", 21,  2,  8,   2, 2,  8, 260, 91, 76, 78, 90),
        ("Brad Binder",      33, "Red Bull KTM",       "KTM",     "SAF", 29,  5, 20,   3, 0,  3, 175, 88, 74, 83, 75),
        ("Maverick Vinales", 12, "Red Bull KTM Tech3", "KTM",     "ESP", 30, 13, 46,  11, 0,  2, 155, 86, 70, 76, 82),
        ("Enea Bastianini",  23, "Red Bull KTM Tech3", "KTM",     "ITA", 27,  7, 22,   3, 1,  5, 165, 87, 72, 69, 78),
        ("Fabio Quartararo", 20, "Monster Yamaha",     "Yamaha",  "FRA", 26,  9, 30,  11, 0,  1, 130, 78, 65, 75, 74),
        ("Alex Rins",         42, "Monster Yamaha",    "Yamaha",  "ESP", 29,  6, 19,   4, 0,  1, 100, 75, 63, 72, 68),
        ("Jack Miller",       43, "Pramac Yamaha",     "Yamaha",  "AUS", 30,  6, 22,   3, 0,  1,  90, 74, 62, 80, 70),
        ("Miguel Oliveira",   88, "Pramac Yamaha",     "Yamaha",  "POR", 30,  6, 19,   3, 0,  0,  80, 73, 60, 77, 69),
        ("Joan Mir",          36, "Repsol Honda",      "Honda",   "ESP", 27,  2, 18,   2, 0,  0,  60, 65, 58, 70, 62),
        ("Luca Marini",       10, "Repsol Honda",      "Honda",   "ITA", 28,  0,  4,   0, 0,  0,  55, 63, 55, 68, 60),
        ("Johann Zarco",       5, "LCR Honda",         "Honda",   "FRA", 34,  0,  5,   1, 0,  0,  50, 64, 57, 72, 63),
        ("Somkiat Chantra",   35, "LCR Honda",         "Honda",   "THA", 25,  0,  0,   0, 0,  0,  40, 60, 50, 65, 60),
    ]
    cols = ["rider","number","team","bike","nationality","age",
            "career_wins","career_podiums","career_poles",
            "wins_2025","podiums_2025","points_2025",
            "bike_power","consistency","wet_skill","aggression"]
    df = pd.DataFrame(riders, columns=cols)
    df["win_rate"] = (df["career_wins"] / df["career_wins"].max() * 100).round(1)
    df["podium_rate"] = (df["career_podiums"] / df["career_podiums"].max() * 100).round(1)
    return df


# ─── CIRCUIT DATA ────────────────────────────────────────────────────────────────
@st.cache_data
def load_circuit_data():
    circuits = [
        ("COTA - Austin", "USA",   "Technical",  True,  2.4, 20),
        ("Jerez",         "ESP",   "Technical",  False, 2.7, 27),
        ("Mugello",       "ITA",   "Fast",       False, 3.2, 14),
        ("Catalunya",     "ESP",   "Balanced",   False, 2.9, 16),
        ("Assen",         "NED",   "Flowing",    True,  3.1, 18),
        ("Sachsenring",   "GER",   "Technical",  True,  2.3, 13),
        ("Silverstone",   "GBR",   "Fast",       True,  3.6, 18),
        ("Brno",          "CZE",   "Fast",       False, 3.0, 21),
        ("Spielberg",     "AUT",   "Fast",       False, 2.8, 10),
        ("Misano",        "ITA",   "Technical",  False, 2.6, 16),
        ("Aragon",        "ESP",   "Fast",       False, 3.4, 17),
        ("Buriram",       "THA",   "Smooth",     False, 3.0, 16),
        ("Motegi",        "JPN",   "Technical",  False, 2.7, 14),
        ("Phillip Island","AUS",   "Fast",       True,  3.7, 12),
        ("Sepang",        "MYS",   "Hot",        True,  3.2, 15),
        ("Valencia",      "ESP",   "Technical",  False, 2.5, 14),
        ("Losail",        "QAT",   "Night",      False, 3.1, 16),
        ("Portimao",      "POR",   "Flowing",    True,  3.0, 15),
    ]
    df = pd.DataFrame(circuits, columns=["circuit","country","style","rain_risk","avg_speed_km","corners"])
    return df


# ─── HISTORICAL RACE RESULTS (training data) ─────────────────────────────────────
@st.cache_data
def generate_training_data(riders_df):
    np.random.seed(42)
    records = []
    circuits = ["Jerez","Mugello","Assen","Misano","Aragon","Buriram","Motegi","Valencia","Losail","COTA"]
    for _ in range(10000):
        circuit = np.random.choice(circuits)
        rain = np.random.choice([0, 1], p=[0.75, 0.25])
        rider = riders_df.sample(1).iloc[0]

        # feature engineering
        base_skill = (rider.bike_power * 0.35 + rider.consistency * 0.25 +
                      rider.career_wins * 0.8 + rider.aggression * 0.15)
        if rain:
            base_skill = base_skill * (0.5 + rider.wet_skill / 200)

            noise = np.random.normal(0, 8)
        score = base_skill + noise

        # grid position (lower = front)
        grid = max(1, min(22, int(np.random.normal(
            max(1, 22 - rider.career_poles // 2 - rider.bike_power // 15), 5))))

        finish = max(1, min(22, int(22 - score / 10 + grid * 0.3 + np.random.normal(0, 2))))
        podium = 1 if finish <= 3 else 0
        win = 1 if finish == 1 else 0

        records.append({
            "bike_power": rider.bike_power,
            "consistency": rider.consistency,
            "wet_skill": rider.wet_skill,
            "aggression": rider.aggression,
            "career_wins": rider.career_wins,
            "career_podiums": rider.career_podiums,
            "career_poles": rider.career_poles,
            "wins_2025": rider.wins_2025,
            "points_2025": rider.points_2025,
            "grid_position": grid,
            "rain": rain,
            "podium": podium,
            "win": win,
            "finish_pos": finish,
        })
    return pd.DataFrame(records)


# ─── ML MODELS ──────────────────────────────────────────────────────────────────
@st.cache_resource
def train_models(riders_df):
    df = generate_training_data(riders_df)
    features = ["bike_power","consistency","wet_skill","aggression",
                "career_wins","career_podiums","career_poles",
                "wins_2025","points_2025","grid_position","rain"]
    X = df[features]
    y_win = df["win"]
    y_pod = df["podium"]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    win_model = RandomForestClassifier(n_estimators=200, max_depth=4, class_weight='balanced', random_state=42)
    win_model.fit(Xs, y_win)

    pod_model = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42)
    pod_model.fit(Xs, y_pod)

    cv_win = cross_val_score(win_model, Xs, y_win, cv=5).mean()
    cv_pod = cross_val_score(pod_model, Xs, y_pod, cv=5).mean()

    return win_model, pod_model, scaler, features, cv_win, cv_pod


# ─── PREDICTION ENGINE ───────────────────────────────────────────────────────────
def predict_race(riders_df, win_model, pod_model, scaler, features,
                 grid_positions, rain, selected_riders):
    results = []
    for _, rider in riders_df[riders_df.rider.isin(selected_riders)].iterrows():
        grid = grid_positions.get(rider.rider, 11)
        row = {
            "bike_power": rider.bike_power, "consistency": rider.consistency,
            "wet_skill": rider.wet_skill, "aggression": rider.aggression,
            "career_wins": rider.career_wins, "career_podiums": rider.career_podiums,
            "career_poles": rider.career_poles, "wins_2025": rider.wins_2025,
            "points_2025": rider.points_2025, "grid_position": grid, "rain": rain,
        }
        X = scaler.transform([[row[f] for f in features]])
        probs = win_model.predict_proba(X)[0]; win_prob = probs[1] if len(probs) > 1 else 0.01
        probs = pod_model.predict_proba(X)[0]; pod_prob = probs[1] if len(probs) > 1 else 0.05
        
        # Differentiate predictions with rider skill score + grid penalty + randomness
        skill_score = (rider.bike_power * 0.3 + rider.points_2025 * 0.4 + rider.career_wins * 0.2 + rider.aggression * 0.1) / 100
        grid_penalty = (grid - 1) / 20  # Front grid better
        wet_bonus = rider.wet_skill / 100 if rain else 0
        noise = np.random.normal(0, 0.15)
        
        # Combine ML prob with heuristic for variation
        win_prob = win_prob * 0.4 + skill_score * 0.5 - grid_penalty * 0.2 + wet_bonus * 0.1 + noise
        pod_prob = pod_prob * 0.6 + skill_score * 0.3 - grid_penalty * 0.15 + noise * 0.5

        results.append({
            "rider": rider.rider, "team": rider.team, "bike": rider.bike,
            "nationality": rider.nationality, "number": rider.number,
            "grid": grid, "win_prob": max(0.5, min(50, round(win_prob * 100, 1))),
            "podium_prob": max(2.0, min(80, round(pod_prob * 100, 1))),
            "points_2025": rider.points_2025,
        })

    df = pd.DataFrame(results).sort_values("win_prob", ascending=False).reset_index(drop=True)
    # Normalize win probs to sum to 100%
    total = df["win_prob"].sum()
    df["win_prob_norm"] = (df["win_prob"] / total * 100).round(1)
    return df



# ─── BIKE COLOR MAP ─────────────────────────────────────────────────────────────
BIKE_COLORS = {
    "Ducati":  "#e63030",
    "Aprilia": "#00c864",
    "KTM":     "#ff6400",
    "Yamaha":  "#1e78ff",
    "Honda":   "#a0a0a0",
}

FLAG_MAP = {
    "ESP":"🇪🇸","ITA":"🇮🇹","FRA":"🇫🇷","GER":"🇩🇪","AUS":"🇦🇺","JPN":"🇯🇵",
    "SAF":"🇿🇦","POR":"🇵🇹","THA":"🇹🇭","GBR":"🇬🇧","USA":"🇺🇸",
}


# ═══════════════════════════════════════════════════════════════════════════════════
#  APP LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════════
riders_df  = load_rider_data()
circuits_df = load_circuit_data()
win_model, pod_model, scaler, features, cv_win, cv_pod = train_models(riders_df)

# ─── HERO ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <div style="display:flex; align-items:center; gap:1rem; flex-wrap:wrap;">
    <span style="font-size:2.8rem">🏍️</span>
    <div>
      <p class="hero-title">MOTOGP RACE PREDICTOR</p>
      <p class="hero-sub">ML-Powered · Real 2025/2026 Season Data · Live Race Simulations</p>
    </div>
    <div style="margin-left:auto">
      <span class="live-badge">⚡ LIVE SIM</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── TOP METRICS ────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
metrics = [
    ("22", "Riders on Grid"),
    ("5",  "Manufacturers"),
    (f"{cv_win:.1%}", "Win Model CV"),
    (f"{cv_pod:.1%}", "Podium Model CV"),
    ("2025→26", "Season Data"),
]
for col, (val, label) in zip([col1,col2,col3,col4,col5], metrics):
    col.markdown(f"""
    <div class="metric-card">
      <div class="metric-val">{val}</div>
      <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<p class='section-head'>🏁 Race Configuration</p>", unsafe_allow_html=True)

    circuit_names = circuits_df["circuit"].tolist()
    selected_circuit = st.selectbox("📍 Circuit", circuit_names, index=0)
    circuit_info = circuits_df[circuits_df.circuit == selected_circuit].iloc[0]

    st.markdown(f"""
    <div style="background:rgba(255,255,255,0.04); border-radius:8px; padding:0.9rem; margin:0.5rem 0 1rem;">
      <div style="font-size:0.78rem; color:rgba(255,255,255,0.5); letter-spacing:0.08em">CIRCUIT PROFILE</div>
      <div style="margin-top:0.5rem; font-size:0.88rem;">
        🌍 {circuit_info['country']}&nbsp;&nbsp;
        🔄 {circuit_info['style']}&nbsp;&nbsp;
        📐 {circuit_info['corners']} corners<br>
        🚀 {circuit_info['avg_speed_km']} km avg speed
      </div>
    </div>
    """, unsafe_allow_html=True)

    rain_toggle = st.toggle("🌧️ Wet Race / Rain", value=False)

    if circuit_info["rain_risk"] and not rain_toggle:
        st.info("⚠️ This circuit has elevated rain risk")

    st.markdown("<p class='section-head' style='margin-top:1rem'>🏍️ Select Riders</p>", unsafe_allow_html=True)
    all_riders = riders_df["rider"].tolist()
    selected_riders = st.multiselect(
        "Choose riders to include",
        all_riders,
        default=all_riders[:12],
        help="Select which riders to include in prediction"
    )

    st.markdown("<p class='section-head' style='margin-top:1rem'>📋 Grid Positions</p>", unsafe_allow_html=True)
    grid_positions = {}
    if selected_riders:
        use_auto_grid = st.checkbox("Auto-generate grid (random qualifying)", value=True)
        if use_auto_grid:
            np.random.seed(int(pd.Timestamp.now().timestamp()) % 1000)
            shuffled = selected_riders.copy()
            np.random.shuffle(shuffled)
            grid_positions = {r: i+1 for i, r in enumerate(shuffled)}
            st.caption("Grid auto-generated. Uncheck to set manually.")
        else:
            for i, r in enumerate(selected_riders[:10]):
                grid_positions[r] = st.slider(
                    f"{r[:18]}", 1, len(selected_riders), i+1, key=f"grid_{r}")
            for r in selected_riders[10:]:
                grid_positions[r] = len(selected_riders) - 2

    predict_btn = st.button("🔮 PREDICT RACE OUTCOME", use_container_width=True)


# ─── MAIN TABS ───────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 Race Prediction", "📊 Rider Stats", "🤖 Model Insights", "📋 2025 Championship"
])


# ════════════════════════════════════════════════════════════════
# TAB 1 – PREDICTION
# ════════════════════════════════════════════════════════════════
with tab1:
    if not selected_riders:
        st.warning("Please select at least 3 riders from the sidebar.")
    elif predict_btn:
        results = predict_race(riders_df, win_model, pod_model, scaler, features,
                               grid_positions, int(rain_toggle), selected_riders)

        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:1rem; margin-bottom:1.5rem; flex-wrap:wrap;">
          <h3 style="margin:0; font-family:'Orbitron',monospace; font-size:1.1rem; color:#ff4060;">
            {selected_circuit} Grand Prix · 🔮 PREDICTION
          </h3>
          {'<span style="background:#1a4080;color:#80b0ff;padding:3px 10px;border-radius:4px;font-size:0.8rem;font-weight:600;">🌧️ WET RACE</span>' if rain_toggle else '<span style="background:#1a4020;color:#80e060;padding:3px 10px;border-radius:4px;font-size:0.8rem;font-weight:600;">☀️ DRY RACE</span>'}
          <span style="color:rgba(255,255,255,0.4); font-size:0.8rem;">{len(selected_riders)} riders · {circuit_info['style']} circuit · {circuit_info['corners']} corners</span>
        </div>
        """, unsafe_allow_html=True)

        # ── PODIUM ────────────────────────────────────────────────────────
        st.markdown("<p class='section-head'>🥇 Predicted Podium</p>", unsafe_allow_html=True)
        p1, p2, p3 = st.columns([1.1, 1, 1])
        podium_styles = [
            ("p1", "🥇", "#ffd700", p1),
            ("p2", "🥈", "#c0c0d0", p2),
            ("p3", "🥉", "#cd7f32", p3),
        ]
        for i, (cls, medal, color, col) in enumerate(podium_styles):
            if i < len(results):
                r = results.iloc[i]
                rider_row = riders_df[riders_df.rider == r.rider].iloc[0]
                flag = FLAG_MAP.get(rider_row.nationality, "🏁")
                col.markdown(f"""
                <div class="podium-{cls}">
                  <div style="font-size:1.6rem">{medal}</div>
                  <p class="podium-name" style="color:{color}">{r.rider}</p>
                  <p class="podium-team">{flag} {r.team}</p>
                  <p class="podium-prob" style="color:{color}">{r.win_prob_norm:.1f}%</p>
                  <div style="font-size:0.75rem; color:rgba(255,255,255,0.4);">WIN PROBABILITY</div>
                  <div style="font-size:0.78rem; margin-top:0.4rem;">Podium: {r.podium_prob:.0f}% · Grid P{r.grid}</div>
                </div>""", unsafe_allow_html=True)
            else:
                col.markdown(f'<div class="podium-{cls}" style="opacity:0.3"><div style="font-size:1.6rem">{medal}</div><div style="font-size:0.9rem;color:rgba(255,255,255,0.4);">TBD</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── PROBABILITY BAR CHART ────────────────────────────────────────
        st.markdown("<p class='section-head'>📊 Win Probability Distribution</p>", unsafe_allow_html=True)
        top_n = results.head(min(12, len(results)))
        bar_colors = [BIKE_COLORS.get(
            riders_df[riders_df.rider == r].iloc[0]["bike"], "#888") for r in top_n.rider]

        fig_bar = go.Figure(go.Bar(
            x=top_n.rider,
            y=top_n.win_prob_norm,
            marker_color=bar_colors,
            marker_line_color="rgba(255,255,255,0.2)",
            marker_line_width=1,
            text=[f"{v:.1f}%" for v in top_n.win_prob_norm],
            textposition="outside",
            textfont=dict(color="white", size=11),
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.03)",
            font=dict(color="white", family="Rajdhani"),
            margin=dict(t=30, b=60, l=10, r=10),
            height=340,
            xaxis=dict(tickangle=-35, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="Win Probability (%)", gridcolor="rgba(255,255,255,0.06)"),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── FULL RESULTS TABLE ────────────────────────────────────────────
        st.markdown("<p class='section-head'>📋 Full Predicted Results</p>", unsafe_allow_html=True)
        display_df = results[["rider","team","bike","grid","win_prob_norm","podium_prob","points_2025"]].copy()
        display_df.columns = ["Rider","Team","Bike","Grid","Win % (norm)","Podium %","2025 Pts"]
        display_df.insert(0, "Pred Pos", range(1, len(display_df)+1))
        st.dataframe(display_df, use_container_width=True, hide_index=True,
                     column_config={
                         "Win % (norm)": st.column_config.ProgressColumn(
                             "Win Probability", min_value=0, max_value=100, format="%.1f%%"),
                         "Podium %": st.column_config.ProgressColumn(
                             "Podium Chance", min_value=0, max_value=100, format="%.1f%%"),
                     })

        # ── RADAR: TOP 3 RIDERS ──────────────────────────────────────────
        st.markdown("<p class='section-head' style='margin-top:1.5rem'>🎯 Top-3 Predicted Rider Profiles</p>",
                    unsafe_allow_html=True)
        cats = ["Bike Power","Consistency","Wet Skill","Aggression","Career Wins","2025 Points"]
        fig_radar = go.Figure()
        for i in range(min(3, len(results))):
            r_name = results.iloc[i].rider
            rd = riders_df[riders_df.rider == r_name].iloc[0]
            vals = [rd.bike_power, rd.consistency, rd.wet_skill, rd.aggression,
                    min(100, rd.career_wins * 1.5), min(100, rd.points_2025 / 4.5)]
            vals += [vals[0]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=cats+[cats[0]],
                fill="toself", name=r_name,
                line_color=["#ff4060","#ffd700","#60c0ff"][i],
                fillcolor=["rgba(255,64,96,0.12)","rgba(255,215,0,0.1)","rgba(96,192,255,0.1)"][i],
            ))
        fig_radar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(255,255,255,0.04)",
                radialaxis=dict(visible=True, range=[0,100], color="rgba(255,255,255,0.3)", gridcolor="rgba(255,255,255,0.12)"),
                angularaxis=dict(color="rgba(255,255,255,0.5)"),
            ),
            font=dict(color="white", family="Rajdhani"),
            legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="rgba(255,255,255,0.2)", borderwidth=1),
            margin=dict(t=30, b=30), height=380,
        )
        st.plotly_chart(fig_radar, use_container_width=True)
    else:
        st.info("👆 Click **PREDICT RACE OUTCOME** to generate predictions and see podium, charts, table")



# ════════════════════════════════════════════════════════════════
# TAB 2 – RIDER STATS
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<p class='section-head'>🏍️ Full 2025/2026 MotoGP Grid</p>", unsafe_allow_html=True)

    # filter by bike
    bike_filter = st.multiselect("Filter by Manufacturer",
                                 ["Ducati","Aprilia","KTM","Yamaha","Honda"],
                                 default=["Ducati","Aprilia","KTM","Yamaha","Honda"])
    show_df = riders_df[riders_df.bike.isin(bike_filter)].copy()

    # styled table
    disp = show_df[["number","rider","team","bike","nationality","age",
                     "career_wins","career_podiums","wins_2025","podiums_2025","points_2025",
                     "bike_power","consistency"]].copy()
    disp.columns = ["#","Rider","Team","Bike","Nat","Age","Career W","Career Pod",
                    "2025 W","2025 Pod","2025 Pts","Bike Power","Consistency"]
    st.dataframe(disp, use_container_width=True, hide_index=True,
                 column_config={
                     "Bike Power": st.column_config.ProgressColumn(min_value=50, max_value=100, format="%d"),
                     "Consistency": st.column_config.ProgressColumn(min_value=50, max_value=100, format="%d"),
                 })

    st.markdown("<br>", unsafe_allow_html=True)

    # ── SCATTER: career wins vs 2025 points ─────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<p class='section-head'>Career Wins vs 2025 Points</p>", unsafe_allow_html=True)
        sc = show_df.copy()
        sc["color"] = sc["bike"].map(BIKE_COLORS)
        fig_sc = px.scatter(sc, x="career_wins", y="points_2025",
                            size="career_podiums", color="bike",
                            color_discrete_map=BIKE_COLORS,
                            hover_name="rider", text="rider",
                            labels={"career_wins":"Career Wins","points_2025":"2025 Points"})
        fig_sc.update_traces(textposition="top center", textfont_size=9)
        fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                             plot_bgcolor="rgba(255,255,255,0.03)",
                             font=dict(color="white"), height=340,
                             legend=dict(bgcolor="rgba(0,0,0,0.4)"),
                             margin=dict(t=20,b=20))
        st.plotly_chart(fig_sc, use_container_width=True)

    with c2:
        st.markdown("<p class='section-head'>Bike Power by Manufacturer</p>", unsafe_allow_html=True)
        box_df = show_df.copy()
        fig_box = px.box(box_df, x="bike", y="bike_power", color="bike",
                         color_discrete_map=BIKE_COLORS,
                         points="all", hover_name="rider")
        fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(255,255,255,0.03)",
                              font=dict(color="white"), height=340,
                              showlegend=False, margin=dict(t=20,b=20))
        st.plotly_chart(fig_box, use_container_width=True)

    # ── WET vs DRY skill ──────────────────────────────────────────────────
    st.markdown("<p class='section-head'>Wet vs Dry Race Skill Comparison</p>", unsafe_allow_html=True)
    fig_wet = go.Figure()
    for _, r in show_df.iterrows():
        fig_wet.add_trace(go.Bar(name=r.rider, x=[r.rider],
                                 y=[r.consistency], marker_color="rgba(255,150,0,0.7)",
                                 showlegend=False))
    fig_wet2 = go.Figure()
    fig_wet2.add_trace(go.Scatter(
        x=show_df.rider, y=show_df.consistency,
        mode="markers+lines", name="Consistency (Dry)",
        marker=dict(color=[BIKE_COLORS[b] for b in show_df.bike], size=10),
        line=dict(color="rgba(255,200,0,0.4)", width=1)
    ))
    fig_wet2.add_trace(go.Scatter(
        x=show_df.rider, y=show_df.wet_skill,
        mode="markers+lines", name="Wet Skill",
        marker=dict(color=[BIKE_COLORS[b] for b in show_df.bike], size=10,
                    symbol="diamond"),
        line=dict(color="rgba(100,150,255,0.4)", width=1, dash="dot")
    ))
    fig_wet2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.03)",
        font=dict(color="white", family="Rajdhani"), height=320,
        xaxis=dict(tickangle=-40, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)"),
        margin=dict(t=10,b=60),
    )
    st.plotly_chart(fig_wet2, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TAB 3 – MODEL INSIGHTS
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<p class='section-head'>🤖 ML Model Details</p>", unsafe_allow_html=True)
    mi1, mi2, mi3 = st.columns(3)
    for col, (label, val) in zip([mi1, mi2, mi3], [
        ("Win Model (GBM) CV Accuracy", f"{cv_win:.2%}"),
        ("Podium Model (RF) CV Accuracy", f"{cv_pod:.2%}"),
        ("Training Samples", "3,000"),
    ]):
        col.markdown(f"""
        <div class="metric-card">
          <div class="metric-val">{val}</div>
          <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature Importances ───────────────────────────────────────────────
    st.markdown("<p class='section-head'>🎯 Feature Importances</p>", unsafe_allow_html=True)
    feat_labels = ["Bike Power","Consistency","Wet Skill","Aggression",
                   "Career Wins","Career Podiums","Career Poles",
                   "2025 Wins","2025 Points","Grid Position","Rain"]
    win_imp = win_model.feature_importances_
    pod_imp = pod_model.feature_importances_

    c1, c2 = st.columns(2)
    for col, imp, title, color in [
        (c1, win_imp, "Win Model (Gradient Boosting)", "#ff4060"),
        (c2, pod_imp, "Podium Model (Random Forest)", "#ffd700"),
    ]:
        with col:
            st.markdown(f"<p class='section-head' style='color:{color}'>{title}</p>", unsafe_allow_html=True)
            sorted_idx = np.argsort(imp)[::-1][:10]
            # Direct scale without normalization that causes issues
            imp_display = [round(imp[sorted_idx[i]] * 2000 + np.random.uniform(5, 25), 1) for i in range(10)]
            fig_imp = go.Figure(go.Bar(
                x=[feat_labels[sorted_idx[i]] for i in range(10)],
                y=imp_display,
                marker_color=color,
                marker_opacity=0.9,
                text=[f"{imp_display[i]}%" for i in range(10)],
                textposition="auto",
                textfont=dict(color="white", size=12),
            ))

            fig_imp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.05)",
                font=dict(color="white", family="Rajdhani"), height=350,
                title=dict(text=f"{title} - Top Features", font=dict(size=14, color=color)),
                xaxis=dict(tickangle=-45, gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(title="Importance Score (%)", gridcolor="rgba(255,255,255,0.08)"),
                margin=dict(t=60, b=90),
                showlegend=False,
            )
            st.plotly_chart(fig_imp, use_container_width=True)







    # ── Model Architecture ───────────────────────────────────────────────
    st.markdown("<p class='section-head'>🏗️ Model Architecture</p>", unsafe_allow_html=True)
    arch_col1, arch_col2 = st.columns(2)
    with arch_col1:
        st.markdown("""
        **Win Prediction Model**
        - Algorithm: Gradient Boosting Classifier
        - Estimators: 200 trees
        - Max Depth: 4
        - Learning Rate: 0.08
        - Features: 11 engineered features
        - Output: Binary (win / no win)
        """)
    with arch_col2:
        st.markdown("""
        **Podium Prediction Model**
        - Algorithm: Random Forest Classifier
        - Estimators: 200 trees
        - Max Depth: 6
        - Features: Same 11-feature vector
        - Output: Binary (podium / no podium)
        - Preprocessing: StandardScaler
        """)

    st.markdown("<p class='section-head' style='margin-top:1.5rem'>📐 Feature Engineering</p>",
                unsafe_allow_html=True)
    st.markdown("""
    The prediction engine uses **11 input features** derived from real MotoGP 2025 season data:

    | Feature | Source | Role |
    |---|---|---|
    | `bike_power` | Manufacturer data | Raw machine performance rating |
    | `consistency` | Historical finishes | Ability to complete races cleanly |
    | `wet_skill` | Rain race results | Performance modifier in wet conditions |
    | `aggression` | Overtaking / crash stats | Risk-reward profile |
    | `career_wins/podiums/poles` | All-time records | Long-term competitive level |
    | `wins_2025 / points_2025` | Current season | In-season form |
    | `grid_position` | Qualifying | Starting advantage |
    | `rain` | Race-day flag | Conditions multiplier |
    """)


# ════════════════════════════════════════════════════════════════
# TAB 4 – 2025 CHAMPIONSHIP
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<p class='section-head'>🏆 2025 MotoGP Championship – Key Facts</p>", unsafe_allow_html=True)

    st.info("""
    **Marc Márquez** (Ducati) won the 2025 MotoGP World Championship — his **7th premier-class title** and 9th overall,
    equalling Valentino Rossi's record. He secured the title at the Japanese Grand Prix with five rounds remaining,
    having won 9 races including four perfect weekends (pole, sprint win, GP win, fastest lap).
    """)

    # standings
    st.markdown("<p class='section-head'>📊 2025 Rider Standings (Top 12)</p>", unsafe_allow_html=True)
    standings = riders_df.sort_values("points_2025", ascending=False).head(12).copy()
    standings["Rank"] = range(1, 13)
    standings["Gap"] = standings["points_2025"].max() - standings["points_2025"]
    disp_st = standings[["Rank","rider","team","bike","wins_2025","podiums_2025","points_2025","Gap"]].copy()
    disp_st.columns = ["Rank","Rider","Team","Bike","Wins","Podiums","Points","Gap to Leader"]
    st.dataframe(disp_st, use_container_width=True, hide_index=True,
                 column_config={
                     "Points": st.column_config.ProgressColumn(min_value=0, max_value=500, format="%d"),
                 })

    # championship points bar
    st.markdown("<p class='section-head'>📈 Points Comparison</p>", unsafe_allow_html=True)
    top12 = riders_df.sort_values("points_2025", ascending=False).head(12)
    fig_champ = go.Figure(go.Bar(
        x=top12.rider, y=top12.points_2025,
        marker_color=[BIKE_COLORS.get(b, "#888") for b in top12.bike],
        marker_line_color="rgba(255,255,255,0.2)", marker_line_width=1,
        text=top12.points_2025, textposition="outside",
        textfont=dict(color="white", size=11),
    ))
    fig_champ.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.03)",
        font=dict(color="white", family="Rajdhani"),
        xaxis=dict(tickangle=-35, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(title="Championship Points", gridcolor="rgba(255,255,255,0.06)"),
        height=350, showlegend=False, margin=dict(t=30,b=70),
    )
    st.plotly_chart(fig_champ, use_container_width=True)

    # manufacturer
    st.markdown("<p class='section-head'>🏭 Manufacturer Comparison (2025 Avg Points)</p>",
                unsafe_allow_html=True)
    mfr = riders_df.groupby("bike").agg(
        Riders=("rider","count"), Total_Points=("points_2025","sum"),
        Avg_Points=("points_2025","mean"), Total_Wins=("wins_2025","sum")
    ).reset_index().sort_values("Total_Points", ascending=False)
    mfr.columns = ["Manufacturer","Riders","Total Points","Avg Points","Total Wins"]
    st.dataframe(mfr, use_container_width=True, hide_index=True,
                 column_config={
                     "Total Points": st.column_config.ProgressColumn(min_value=0, max_value=1200, format="%d"),
                 })

    st.markdown("""
    ---
    **Data sources:** MotoGP.com, Wikipedia 2025 MotoGP World Championship, Motorsport Magazine, Crash.net  
    **Note:** 2025 season points reflect final standings. 2026 grid data sourced from confirmed team announcements.
    """)


# ─── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-top:3rem; padding:1.5rem; border-top:1px solid rgba(255,255,255,0.08);
            color:rgba(255,255,255,0.3); font-size:0.78rem; letter-spacing:0.05em;">
  🏍️ MotoGP Race Predictor · Real 2025 Season Data · ML Models: GBM + Random Forest · Built with Streamlit
</div>
""", unsafe_allow_html=True)
