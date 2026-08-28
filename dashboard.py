from __future__ import annotations

import random
import sys
import time
import math
import html
from pathlib import Path
from statistics import mean, pstdev

import altair as alt
import folium
from folium import plugins
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from starbucks_routes.algorithms import (
    ant_colony_optimisation,
    brute_force,
    forest_algorithm,
    genetic_algorithm,
)
from starbucks_routes.data import (
    DATASET_LAST_UPDATED,
    DATASET_SOURCE_NOTE,
    EMIRATE_DATASETS,
    WAREHOUSES,
)
from starbucks_routes.dashboard_utils import stores_to_dataframe
from starbucks_routes.metrics import RouteEvaluator, haversine_distance
from starbucks_routes.models import MallStop, Warehouse

st.set_page_config(
    page_title="Starbucks Delivery Route Optimisation & Dispatch Dashboard",
    page_icon="S",
    layout="wide",
)

OBJECTIVES = ["Minimise Distance", "Minimise Cost"]
ROUTE_MODES = ["Single Route", "Regional Hub Route"]
SCENARIOS = ["Starbucks UAE Dataset", "Stirling Toy Benchmark"]
ALGORITHMS = [
    "Genetic Algorithm",
    "Ant Colony Optimisation",
    "Forest-inspired Algorithm",
    "Brute Force",
    "Nearest Neighbour",
    "Original Order",
]
SHORT = {
    "Genetic Algorithm": "GA",
    "Ant Colony Optimisation": "ACO",
    "Forest-inspired Algorithm": "Forest",
    "Brute Force": "Brute",
    "Nearest Neighbour": "NN",
    "Original Order": "Original",
}
HUB_ASSIGNMENTS = {
    "Abu Dhabi": "Abu Dhabi Regional Warehouse",
    "Al Ain": "Abu Dhabi Regional Warehouse",
    "Al Wathba": "Abu Dhabi Regional Warehouse",
    "Dubai": "Dubai Regional Warehouse",
    "Sharjah": "Dubai Regional Warehouse",
    "Ajman": "Dubai Regional Warehouse",
    "Umm Al Quwain": "Dubai Regional Warehouse",
    "Ras Al Khaimah": "Dubai Regional Warehouse",
    "Fujairah": "Dubai Regional Warehouse",
}
COLORS = ["#00754A", "#00A862", "#2EAADC", "#8BC34A", "#D6A85A", "#667085"]
CHART_COLOR_MAP = {
    "Genetic Algorithm": "#00754A",
    "Ant Colony Optimisation": "#00A862",
    "Forest-inspired Algorithm": "#2EAADC",
    "Brute Force": "#D6A85A",
    "Nearest Neighbour": "#8BC34A",
    "Original Order": "#667085",
    "GA": "#00754A",
    "ACO": "#00A862",
    "Forest": "#2EAADC",
    "Brute": "#D6A85A",
    "NN": "#8BC34A",
    "Original": "#667085",
}
MAIN_CHART_HEIGHT_PX = 320
MAIN_FIG_HEIGHT = 4.2
MAIN_FIG_WIDTH = 12
WIDE_FIG_WIDTH = 14
BRUTE_FORCE_SAFE_STORE_LIMIT = 9
MAP_NAME_LABEL_LIMIT = 30
STIRLING_DEPOT = Warehouse("Stirling Depot", 56.1165, -3.9369, "Stirling", "Toy Benchmark Depot")
STIRLING_TOY_DATASET = [
    MallStop("Stirling City Centre Starbucks", 56.1167, -3.9369, "City Centre", "#00754A", 1, "Stirling"),
    MallStop("Stirling Station Starbucks", 56.1190, -3.9350, "Railway Station", "#00754A", 1, "Stirling"),
    MallStop("University of Stirling Starbucks", 56.1456, -3.9197, "University", "#00754A", 1, "Stirling"),
    MallStop("Causewayhead Starbucks", 56.1388, -3.9238, "Causewayhead", "#00754A", 1, "Stirling"),
    MallStop("Stirling Castle Cafe Stop", 56.1239, -3.9474, "Castle Area", "#00754A", 1, "Stirling"),
    MallStop("Bridge of Allan Starbucks", 56.1540, -3.9460, "Bridge of Allan", "#00754A", 1, "Stirling"),
    MallStop("Bannockburn Starbucks", 56.0920, -3.9105, "Bannockburn", "#00754A", 1, "Stirling"),
]


def page_css(theme: str) -> str:
    if theme == "Dark Mode":
        palette = {
            "bg": "#101828",
            "card": "#182230",
            "sidebar": "#111827",
            "text": "#f8fafc",
            "muted": "#cbd5e1",
            "border": "#344054",
            "accent": "#12B76A",
            "input": "#1F2937",
            "input_text": "#ffffff",
            "tab_active_bg": "#12B76A",
            "tab_active_text": "#ffffff",
            "soft": "#1D2939",
            "hero": "#0B1220",
            "grid": "rgba(18,183,106,.075)",
            "route_pattern": "rgba(18,183,106,.16)",
            "pin_soft": "rgba(18,183,106,.14)",
        }
    else:
        palette = {
            "bg": "#F7F9FC",
            "card": "#ffffff",
            "sidebar": "#ffffff",
            "text": "#101828",
            "muted": "#667085",
            "border": "#D8DEE8",
            "accent": "#006B5B",
            "input": "#ffffff",
            "input_text": "#101828",
            "tab_active_bg": "#E8F5F1",
            "tab_active_text": "#006B5B",
            "soft": "#EEF4F8",
            "hero": "#FFFFFF",
            "grid": "rgba(0,107,91,.055)",
            "route_pattern": "rgba(0,107,91,.12)",
            "pin_soft": "rgba(0,107,91,.10)",
        }
    return f"""
    <style>
    :root {{
      --bg:{palette["bg"]}; --card:{palette["card"]}; --sidebar:{palette["sidebar"]};
      --text:{palette["text"]}; --muted:{palette["muted"]}; --border:{palette["border"]};
      --accent:{palette["accent"]}; --input:{palette["input"]}; --input-text:{palette["input_text"]};
      --tab-active-bg:{palette["tab_active_bg"]}; --tab-active-text:{palette["tab_active_text"]};
      --soft:{palette["soft"]}; --hero:{palette["hero"]}; --light-green:#E8F5F1;
      --map-grid:{palette["grid"]}; --route-pattern:{palette["route_pattern"]};
      --pin-soft:{palette["pin_soft"]};
    }}
    .stApp {{
      background-color:var(--bg);
      background-image:
        linear-gradient(var(--map-grid) 1px, transparent 1px),
        linear-gradient(90deg, var(--map-grid) 1px, transparent 1px);
      background-size:44px 44px;
      color:var(--text);
    }}
    header[data-testid="stHeader"] {{ display:none !important; height:0 !important; }}
    div[data-testid="stToolbar"] {{ display:none !important; }}
    div[data-testid="stDecoration"] {{ display:none !important; }}
    section[data-testid="stSidebar"] {{ background:var(--sidebar); border-right:1px solid var(--border); }}
    section[data-testid="stSidebar"] > div {{ padding-top:1rem; }}
    .block-container {{ max-width:1640px; padding-top:.8rem; padding-left:1.35rem; padding-right:1.35rem; }}
    h1,h2,h3,h4,h5,h6,p,span,label,div {{ color:var(--text); }}
    .muted, .small-note {{ color:var(--muted); }}
    .brand-card {{
      display:flex; gap:11px; align-items:center; padding:13px;
      background:
        linear-gradient(135deg,var(--card),var(--soft));
      border:1px solid var(--border); border-radius:16px; margin-bottom:14px;
      box-shadow:0 10px 28px rgba(16,24,40,.06);
    }}
    .brand-logo {{
      width:48px; height:48px; border-radius:50%;
      background:radial-gradient(circle at 50% 50%, #008248 0 48%, var(--accent) 49% 100%);
      color:#fff; display:flex; align-items:center; justify-content:center;
      font-size:22px; font-weight:900; box-shadow:inset 0 0 0 5px rgba(255,255,255,.16), 0 0 0 4px var(--pin-soft);
      flex:0 0 auto; position:relative; overflow:hidden;
    }}
    .brand-logo::before {{
      content:""; position:absolute; inset:7px; border:1.5px solid rgba(255,255,255,.55);
      border-radius:50%;
    }}
    .brand-logo::after {{
      content:""; position:absolute; width:2px; height:28px; background:rgba(255,255,255,.58);
      transform:rotate(38deg); border-radius:999px;
    }}
    .brand-logo span {{ position:relative; z-index:1; color:#fff !important; }}
    .brand-title {{ font-weight:850; font-size:18px; line-height:1.1; }}
    .brand-sub {{ color:var(--muted); font-size:13px; }}
    .app-header {{
      display:grid; grid-template-columns:minmax(0,1fr); align-items:center; gap:12px;
      margin:0 0 10px; padding:18px 22px; background:var(--hero);
      border:1px solid var(--border); border-radius:18px;
      box-shadow:0 14px 34px rgba(16,24,40,.07); min-height:104px;
      position:relative; overflow:hidden;
    }}
    .app-header::before {{
      content:""; position:absolute; inset:0;
      background-image:
        radial-gradient(circle at 84% 24%, var(--pin-soft) 0 5px, transparent 6px),
        radial-gradient(circle at 68% 68%, var(--pin-soft) 0 4px, transparent 5px),
        linear-gradient(128deg, transparent 0 58%, var(--route-pattern) 58.2% 58.8%, transparent 59%),
        linear-gradient(150deg, transparent 0 69%, var(--route-pattern) 69.2% 69.8%, transparent 70%);
      pointer-events:none;
    }}
    .app-header > div {{ position:relative; z-index:1; }}
    .app-title {{ font-size:clamp(25px,2vw,32px); font-weight:900; line-height:1.18; margin:0; color:var(--text); max-width:1180px; letter-spacing:0; }}
    .app-subtitle {{ color:var(--muted); font-size:15px; margin-top:6px; max-width:900px; }}
    .header-badge-row {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:11px; }}
    .header-badge {{
      display:inline-flex; align-items:center; gap:6px; padding:6px 10px;
      border-radius:999px; background:var(--soft); border:1px solid var(--border);
      color:var(--text); font-size:12px; font-weight:850;
    }}
    .header-badge::before {{
      content:""; width:8px; height:8px; border-radius:50%; background:var(--accent);
      box-shadow:12px 0 0 var(--route-pattern);
    }}
    .theme-align-card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:10px 12px; min-height:72px; display:flex; align-items:center; justify-content:center; box-shadow:0 10px 24px rgba(16,24,40,.05); }}
    .theme-switch-title {{ color:var(--muted); font-size:11px; font-weight:900; text-transform:uppercase; letter-spacing:.06em; margin-bottom:4px; }}
    .filter-card,.scenario-card,.chart-card,.insight-card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:11px 14px; margin:8px 0 12px; box-shadow:0 12px 30px rgba(16,24,40,.06); }}
    .filter-title {{ display:flex; align-items:center; gap:8px; font-size:15px; font-weight:850; margin-bottom:3px; }}
    .setup-title {{ font-size:17px; font-weight:950; color:var(--text); margin-bottom:2px; display:flex; align-items:center; gap:8px; }}
    .setup-title::before {{ content:""; width:11px; height:11px; border-radius:50%; background:var(--accent); box-shadow:16px 0 0 var(--route-pattern); }}
    .setup-row-note {{ color:var(--muted); font-size:12.5px; margin-bottom:8px; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:var(--border) !important; background:var(--card) !important; border-radius:18px !important; box-shadow:0 12px 30px rgba(16,24,40,.06); }}
    .section-heading {{ margin:14px 0 8px; }}
    .section-heading-title {{ color:var(--text); font-size:19px; font-weight:900; }}
    .section-heading-sub {{ color:var(--muted); font-size:13px; margin-top:2px; }}
    .filter-card div[data-testid="stVerticalBlock"] {{ gap:.18rem; }}
    .filter-card label {{ font-size:11.5px !important; margin-bottom:2px !important; }}
    .setup-help {{ color:var(--muted); font-size:12px; margin:-1px 0 8px; }}
    .filter-card .stButton > button {{ margin-top:19px; min-height:43px; }}
    div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button {{ margin-top:0; min-height:43px; }}
    .run-button-spacer {{ height:26px; }}
    .scenario-card {{ border-left:7px solid var(--accent); }}
    .kpi-card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:12px 14px; min-height:78px; display:grid; grid-template-columns:30px minmax(0,1fr); gap:10px; align-items:start; box-shadow:0 10px 26px rgba(16,24,40,.05); }}
    .kpi-icon {{ width:30px; height:30px; border-radius:10px; background:var(--soft); color:var(--accent); display:flex; align-items:center; justify-content:center; font-size:15px; font-weight:900; }}
    .kpi-label {{ color:var(--muted); font-weight:750; font-size:10.5px; margin-bottom:4px; white-space:nowrap; }}
    .kpi-value {{ color:var(--text); font-weight:900; font-size:clamp(14px,0.95vw,18px); line-height:1.18; white-space:normal; overflow-wrap:normal; word-break:normal; hyphens:none; }}
    .kpi-note {{ color:var(--muted); font-size:10.5px; margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
    .summary-grid {{ display:grid; grid-template-columns:repeat(4,minmax(170px,1fr)); gap:16px; }}
    .summary-label {{ color:var(--muted); font-size:13px; font-weight:750; }}
    .summary-value {{ color:var(--text); font-size:18px; font-weight:850; overflow-wrap:anywhere; }}
    div[data-baseweb="select"] {{ min-width:100% !important; }}
    div[data-baseweb="select"] > div {{ background:var(--input) !important; color:var(--input-text) !important; border:1px solid var(--border) !important; border-radius:10px !important; min-height:39px; box-shadow:none !important; overflow:hidden; }}
    div[data-baseweb="select"] span, div[data-baseweb="select"] div {{ color:var(--input-text) !important; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
    div[data-baseweb="select"] [data-baseweb="icon"] {{ color:var(--muted) !important; }}
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {{ background:var(--card) !important; color:var(--text) !important; border:1px solid var(--border) !important; border-radius:10px !important; box-shadow:0 14px 30px rgba(16,24,40,.20) !important; }}
    div[data-baseweb="popover"] li, ul[role="listbox"] li, div[role="option"] {{ background:var(--card) !important; color:var(--text) !important; }}
    div[data-baseweb="popover"] li *, ul[role="listbox"] li *, div[role="option"] * {{ color:var(--text) !important; }}
    div[data-baseweb="popover"] li:hover, ul[role="listbox"] li:hover, div[role="option"]:hover {{ background:var(--light-green) !important; color:#101828 !important; }}
    div[data-baseweb="popover"] li:hover *, ul[role="listbox"] li:hover *, div[role="option"]:hover * {{ color:#101828 !important; }}
    input, textarea {{ background:var(--input) !important; color:var(--input-text) !important; border:1px solid var(--border) !important; border-radius:10px !important; min-height:39px; }}
    div[data-testid="stNumberInput"] button {{ background:var(--input) !important; color:var(--input-text) !important; border:1px solid var(--border) !important; opacity:1 !important; }}
    div[data-testid="stNumberInput"] button svg {{ fill:var(--input-text) !important; color:var(--input-text) !important; }}
    div[data-testid="stNumberInput"] input {{ border:1.5px solid var(--border) !important; box-shadow:inset 0 0 0 1px rgba(0,168,98,.16); }}
    div[data-testid="stNumberInput"] {{ margin-bottom:8px; }}
    .stButton > button {{
      background:linear-gradient(135deg,var(--accent),#0E9384) !important;
      color:white !important; border:1px solid var(--accent) !important;
      border-radius:12px !important; min-height:40px; font-weight:850;
      box-shadow:0 12px 20px rgba(0,107,91,.20);
    }}
    .stButton > button::before {{ content:""; display:inline-block; width:8px; height:8px; border-radius:50%; background:#fff; margin-right:9px; box-shadow:13px 0 0 rgba(255,255,255,.58); }}
    div[data-testid="stExpander"] {{ background:var(--card); border:1px solid var(--border); border-radius:14px; overflow:hidden; box-shadow:0 8px 20px rgba(16,24,40,.04); }}
    div[data-testid="stExpander"] summary {{ background:var(--soft); color:var(--text) !important; min-height:38px; }}
    div[data-testid="stExpander"] h3 {{ font-size:24px; margin-bottom:12px; }}
    div[data-testid="stDataFrame"] {{
      border:1px solid var(--border); border-radius:10px; overflow:auto;
      background:var(--card) !important;
      color:var(--text) !important;
    }}
    div[data-testid="stDataFrame"] * {{ color:var(--text) !important; }}
    div[data-testid="stDataFrame"] [role="grid"],
    div[data-testid="stDataFrame"] [role="row"],
    div[data-testid="stDataFrame"] [role="gridcell"],
    div[data-testid="stDataFrame"] [role="columnheader"] {{
      background:var(--card) !important;
      color:var(--text) !important;
      border-color:var(--border) !important;
    }}
    div[data-testid="stTable"], div[data-testid="stTable"] * {{
      background:var(--card) !important;
      color:var(--text) !important;
      border-color:var(--border) !important;
    }}
    div[data-testid="stCheckbox"] {{ min-width:190px; }}
    div[data-testid="stCheckbox"] label {{ display:flex !important; align-items:center !important; gap:8px !important; padding:7px 10px !important; min-height:36px !important; border:1px solid var(--border); border-radius:999px; background:var(--input); box-shadow:0 1px 2px rgba(16,24,40,.04); }}
    div[data-testid="stCheckbox"] label p {{ white-space:nowrap !important; word-break:normal !important; overflow:visible !important; font-size:12.5px !important; color:var(--text) !important; }}
    div[data-testid="stCheckbox"] [data-testid="stMarkdownContainer"] {{ overflow:visible !important; }}
    div[data-testid="stCheckbox"] [data-baseweb="checkbox"] {{ flex:0 0 auto !important; }}
    div[data-testid="stRadio"] label {{ color:var(--text) !important; }}
    div[data-testid="stRadio"] label p {{ font-size:13px !important; line-height:1 !important; font-weight:850 !important; }}
    .stTabs [data-baseweb="tab-list"] {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:4px; gap:4px; margin-top:8px; box-shadow:0 10px 24px rgba(16,24,40,.05); }}
    .stTabs [data-baseweb="tab"] {{ background:transparent !important; border:0; color:var(--muted) !important; border-radius:10px; padding:7px 14px; flex:1; justify-content:center; min-height:36px; }}
    .stTabs [data-baseweb="tab"] * {{ color:var(--muted) !important; }}
    .stTabs [aria-selected="true"] {{ background:var(--tab-active-bg) !important; color:var(--tab-active-text) !important; font-weight:850; }}
    .stTabs [aria-selected="true"] * {{ color:var(--tab-active-text) !important; }}
    .js-plotly-plot .plotly text {{ fill:var(--text) !important; }}
    .js-plotly-plot .plotly .legendtext {{ fill:var(--text) !important; }}
    .js-plotly-plot .plotly .main-svg, .js-plotly-plot .plotly .bg {{ background:var(--card) !important; }}
    .sidebar-panel {{ border:1px solid var(--border); border-radius:16px; background:var(--card); margin:12px 0; overflow:hidden; box-shadow:0 10px 24px rgba(16,24,40,.05); }}
    .sidebar-panel-head {{ background:linear-gradient(135deg,#006B5B,#0E9384); color:white; padding:12px 14px; font-weight:850; position:relative; overflow:hidden; }}
    .sidebar-panel-head::after {{ content:""; position:absolute; right:12px; top:14px; width:46px; height:18px; border-top:2px dashed rgba(255,255,255,.35); transform:rotate(-18deg); }}
    .sidebar-panel-head * {{ color:white !important; }}
    .sidebar-metric {{ display:flex; justify-content:space-between; gap:10px; padding:9px 13px; border-top:1px solid var(--border); }}
    .sidebar-metric-label {{ color:var(--muted); font-size:12px; }}
    .sidebar-metric-value {{ color:var(--text); font-weight:850; text-align:right; }}
    .sidebar-decision {{ padding:12px 14px; border-top:1px solid var(--border); }}
    .sidebar-decision-title {{ color:var(--text); font-size:20px; font-weight:950; line-height:1.12; margin-bottom:7px; }}
    .sidebar-decision-copy {{ color:var(--muted); font-size:12px; line-height:1.45; }}
    .sidebar-stat-grid {{ display:grid; grid-template-columns:1fr; gap:0; }}
    .recommend-card {{ background:#E6F4EF; border:1px solid #B7E3D2; border-radius:12px; padding:18px; color:#101828; min-height:220px; }}
    .recommend-card * {{ color:#101828; }}
    .recommend-badge {{ width:46px; height:46px; border-radius:50%; background:#C8F2DF; color:#00754A; display:flex; align-items:center; justify-content:center; font-size:24px; font-weight:900; margin-bottom:12px; }}
    .element-container:has(.kpi-card) {{ margin-bottom:.45rem; }}
    .badge-row {{ display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 12px; }}
    .badge {{ display:inline-flex; align-items:center; border-radius:999px; padding:6px 10px; background:var(--light-green); color:#00754A; border:1px solid #B7E3D2; font-size:12px; font-weight:850; }}
    .evidence-card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:16px; margin:10px 0; box-shadow:0 10px 24px rgba(16,24,40,.04); }}
    .purpose-card {{
      background:linear-gradient(135deg,var(--card),var(--soft));
      border:1px solid var(--border);
      border-left:6px solid var(--accent);
      border-radius:16px;
      padding:14px 16px;
      margin:10px 0 12px;
      box-shadow:0 12px 30px rgba(16,24,40,.06);
    }}
    .purpose-title {{ color:var(--text); font-size:17px; font-weight:950; margin-bottom:6px; }}
    .purpose-copy {{ color:var(--muted); font-size:13px; line-height:1.5; max-width:1180px; }}
    .purpose-grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin-top:12px; }}
    .purpose-item {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px 11px; }}
    .purpose-item-label {{ color:var(--accent); font-size:10.5px; font-weight:950; text-transform:uppercase; letter-spacing:.05em; margin-bottom:4px; }}
    .purpose-item-value {{ color:var(--text); font-size:13px; font-weight:850; line-height:1.35; }}
    .business-card {{
      background:linear-gradient(135deg,var(--hero),var(--card));
      border:1px solid var(--border);
      border-left:7px solid var(--accent);
      border-radius:18px;
      padding:16px 18px;
      margin:12px 0 14px;
      box-shadow:0 16px 36px rgba(16,24,40,.08);
    }}
    .business-grid {{ display:grid; grid-template-columns:minmax(0,1.35fr) minmax(340px,.75fr); gap:16px; align-items:stretch; }}
    .business-eyebrow {{ color:var(--accent); font-size:11px; font-weight:950; text-transform:uppercase; letter-spacing:.08em; margin-bottom:5px; }}
    .business-title {{ color:var(--text); font-size:clamp(22px,1.8vw,31px); font-weight:950; line-height:1.12; margin-bottom:8px; }}
    .business-copy {{ color:var(--muted); font-size:14px; line-height:1.55; max-width:980px; }}
    .business-tags {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
    .business-tags span {{ display:inline-flex; align-items:center; border-radius:999px; padding:6px 10px; background:var(--soft); border:1px solid var(--border); color:var(--text); font-size:12px; font-weight:850; }}
    .business-metrics {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }}
    .business-metric {{ background:var(--card); border:1px solid var(--border); border-radius:13px; padding:10px 11px; min-height:74px; }}
    .business-metric span {{ display:block; color:var(--muted); font-size:11px; font-weight:850; text-transform:uppercase; letter-spacing:.04em; margin-bottom:5px; }}
    .business-metric b {{ display:block; color:var(--text); font-size:17px; font-weight:950; line-height:1.18; }}
    .business-metric small {{ display:block; color:var(--muted); font-size:10.5px; margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
    .business-benefits {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin-top:12px; }}
    .business-benefits div {{ background:var(--card); border:1px solid var(--border); border-radius:13px; padding:11px 12px; }}
    .business-benefits b {{ display:block; color:var(--text); font-size:13px; margin-bottom:5px; }}
    .business-benefits span {{ color:var(--muted); font-size:12px; line-height:1.45; }}
    .interpretation {{ background:var(--light-green); color:#101828; border-left:4px solid #00754A; border-radius:9px; padding:9px 11px; margin:8px 0 12px; font-size:13px; line-height:1.45; }}
    .mini-grid {{ display:grid; grid-template-columns:repeat(5,minmax(130px,1fr)); gap:10px; }}
    .mini-stat {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:11px; }}
    .mini-stat-label {{ color:var(--muted); font-size:11px; font-weight:800; }}
    .mini-stat-value {{ color:var(--text); font-size:16px; font-weight:900; margin-top:4px; }}
    .command-grid {{ display:none; }}
    .decision-panel {{ background:linear-gradient(135deg,var(--hero),var(--card)); border:1px solid var(--border); border-radius:18px; padding:16px 18px; min-height:132px; box-shadow:0 14px 34px rgba(16,24,40,.08); position:relative; overflow:hidden; }}
    .decision-panel::after {{ content:""; position:absolute; right:-70px; top:-80px; width:210px; height:210px; border-radius:50%; background:rgba(18,183,106,.12); }}
    .decision-eyebrow {{ color:var(--accent); font-size:12px; font-weight:900; text-transform:uppercase; letter-spacing:.08em; }}
    .decision-title {{ color:var(--text); font-size:clamp(22px,1.7vw,30px); font-weight:950; line-height:1.1; margin:6px 0; max-width:900px; }}
    .decision-copy {{ color:var(--muted); font-size:14px; max-width:760px; line-height:1.55; }}
    .decision-badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
    .decision-badge {{ background:var(--soft); border:1px solid var(--border); color:var(--text); border-radius:999px; padding:7px 10px; font-size:12px; font-weight:850; }}
    .stat-board {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
    .stat-tile {{ background:var(--card); border:1px solid var(--border); border-radius:15px; padding:12px; min-height:72px; box-shadow:0 10px 24px rgba(16,24,40,.05); }}
    .stat-label {{ color:var(--muted); font-size:11px; font-weight:850; text-transform:uppercase; letter-spacing:.05em; }}
    .stat-value {{ color:var(--text); font-size:clamp(16px,1.15vw,21px); font-weight:950; margin-top:6px; line-height:1.15; }}
    .stat-note {{ color:var(--muted); font-size:11px; margin-top:6px; }}
    .workspace-grid {{ display:grid; grid-template-columns:minmax(0,1.05fr) minmax(0,.95fr); gap:12px; align-items:start; }}
    .three-grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; align-items:start; }}
    .panel-title {{ font-size:14px; font-weight:950; color:var(--text); margin-bottom:8px; }}
    .panel-caption {{ color:var(--muted); font-size:12px; margin-top:-4px; margin-bottom:8px; }}
    .chart-card {{ overflow:hidden; }}
    .chart-card.full {{ min-height:100%; }}
    .route-note {{ color:var(--muted); font-size:12px; padding:8px 0; }}
    .route-summary-strip {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:linear-gradient(135deg,var(--card),var(--soft)); border:1px solid var(--border); border-left:5px solid var(--accent); border-radius:14px; padding:12px 14px; margin:8px 0 12px; box-shadow:0 10px 24px rgba(16,24,40,.04); }}
    .route-summary-item {{ color:var(--text); font-size:13px; font-weight:850; }}
    .route-summary-item span {{ color:var(--muted); font-weight:700; margin-right:4px; }}
    .validity-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin:10px 0 14px; }}
    .validity-card {{ background:var(--card); border:1px solid var(--border); border-left:5px solid var(--accent); border-radius:14px; padding:14px; min-height:130px; box-shadow:0 10px 24px rgba(16,24,40,.04); }}
    .validity-label {{ color:var(--accent); font-size:11px; font-weight:950; text-transform:uppercase; letter-spacing:.06em; margin-bottom:7px; }}
    .validity-title {{ color:var(--text); font-size:16px; font-weight:950; margin-bottom:6px; }}
    .validity-copy {{ color:var(--muted); font-size:12.5px; line-height:1.48; }}
    .route-loader {{
      background:
        linear-gradient(135deg,var(--card),var(--soft));
      border:1px solid var(--border);
      border-left:6px solid var(--accent);
      border-radius:16px;
      padding:14px 16px;
      margin:10px 0 12px;
      box-shadow:0 14px 34px rgba(16,24,40,.08);
      overflow:hidden;
    }}
    .route-loader-top {{
      display:flex; justify-content:space-between; align-items:center; gap:12px;
      margin-bottom:14px;
    }}
    .route-loader-title {{ font-size:14px; font-weight:950; color:var(--text); }}
    .route-loader-sub {{ font-size:12px; color:var(--muted); margin-top:2px; }}
    .route-loader-badge {{
      flex:0 0 auto; border-radius:999px; padding:6px 10px;
      background:var(--pin-soft); color:var(--accent); border:1px solid var(--route-pattern);
      font-size:12px; font-weight:900;
    }}
    .route-loader-track {{
      position:relative; height:48px; border-radius:14px;
      background:
        linear-gradient(90deg, transparent 0 4%, var(--route-pattern) 4% 4.5%, transparent 4.5% 100%),
        repeating-linear-gradient(90deg, transparent 0 26px, var(--map-grid) 27px 28px);
      border:1px solid var(--border);
      overflow:hidden;
    }}
    .route-loader-line {{
      position:absolute; left:26px; right:26px; top:23px;
      border-top:3px dashed var(--accent);
      opacity:.8;
    }}
    .route-loader-pin {{
      position:absolute; top:14px; width:18px; height:18px; border-radius:50%;
      background:var(--accent); box-shadow:0 0 0 5px var(--pin-soft);
    }}
    .route-loader-pin.start {{ left:22px; }}
    .route-loader-pin.end {{ right:22px; }}
    .route-loader-truck {{
      position:absolute; top:7px; left:18px; font-size:27px;
      animation:routeDrive 2.1s ease-in-out infinite;
      filter:drop-shadow(0 8px 8px rgba(16,24,40,.22));
    }}
    @keyframes routeDrive {{
      0% {{ left:18px; transform:translateY(0) scaleX(1); }}
      48% {{ left:calc(100% - 54px); transform:translateY(-1px) scaleX(1); }}
      50% {{ left:calc(100% - 54px); transform:translateY(-1px) scaleX(-1); }}
      98% {{ left:18px; transform:translateY(0) scaleX(-1); }}
      100% {{ left:18px; transform:translateY(0) scaleX(1); }}
    }}
    @media(max-width:1100px) {{ .command-grid,.workspace-grid,.three-grid {{ grid-template-columns:1fr; }} }}
    @media(max-width:1200px) {{ .validity-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
    @media(max-width:1000px) {{ .summary-grid,.mini-grid,.purpose-grid,.business-grid,.business-benefits {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .app-header {{ grid-template-columns:1fr; }} }}
    @media(max-width:640px) {{ .summary-grid,.mini-grid,.validity-grid,.purpose-grid,.business-grid,.business-metrics,.business-benefits {{ grid-template-columns:1fr; }} }}
    </style>
    """


def fmt_km(value):
    return "N/A" if value is None else f"{value:.2f} km"


def fmt_gbp(value):
    return "N/A" if value is None else f"GBP {value:.2f}"


def fmt_s(value):
    return "N/A" if value is None else f"{value:.3f} s"


def route_loader_html(emirate_name, hub_label, objective_name):
    return f"""
    <div class="route-loader">
      <div class="route-loader-top">
        <div>
          <div class="route-loader-title">Optimising delivery route</div>
          <div class="route-loader-sub">{emirate_name} from {hub_label} · {objective_name}</div>
        </div>
        <div class="route-loader-badge">Dispatch route in progress</div>
      </div>
      <div class="route-loader-track">
        <div class="route-loader-line"></div>
        <div class="route-loader-pin start"></div>
        <div class="route-loader-pin end"></div>
        <div class="route-loader-truck">&#128666;</div>
      </div>
    </div>
    """


def display_hub_name(name):
    if name == "Abu Dhabi Regional Warehouse":
        return "Abu Dhabi Hub"
    if name == "Dubai Regional Warehouse":
        return "Dubai Hub"
    return name


def map_place_label(name, max_chars=24):
    label = str(name).replace("Starbucks", "").replace("Coffee", "").strip(" -")
    label = " ".join(label.split())
    if len(label) > max_chars:
        return label[: max_chars - 3].rstrip() + "..."
    return label or str(name)


def valid_stores(stores):
    return [
        store
        for store in stores
        if (
            store.name
            and store.emirate
            and store.area
            and isinstance(store.lat, (int, float))
            and isinstance(store.lon, (int, float))
        )
    ]


def get_hub(name):
    return next((hub for hub in WAREHOUSES if hub.name == name), WAREHOUSES[0])


def assigned_hub(emirate, strategy, manual_hub):
    if strategy == "Manual Hub Selection":
        return get_hub(manual_hub)
    return get_hub(HUB_ASSIGNMENTS.get(emirate, "Dubai Regional Warehouse"))


def hub_stop(hub):
    return MallStop(hub.name, hub.lat, hub.lon, hub.area, "green", 0, hub.emirate)


def route_objective(evaluator, objective):
    return evaluator.route_cost if objective == "Minimise Cost" else evaluator.route_distance


def nearest_neighbour_route(evaluator):
    """Build a simple baseline route by always visiting the closest open stop."""
    route = [0]
    remaining = set(range(1, len(evaluator.stores)))
    current = 0
    while remaining:
        next_stop = min(remaining, key=lambda idx: evaluator.distance_matrix[current][idx])
        route.append(next_stop)
        remaining.remove(next_stop)
        current = next_stop
    return route


def original_order_route(evaluator):
    return list(range(len(evaluator.stores)))


def enrich_history(history, evaluator, objective):
    """Convert algorithm history into rows that charts can read consistently."""
    rows = []
    for item in history or []:
        route = item.get("route") or []
        if not route:
            continue
        distance = evaluator.route_distance(route)
        cost = evaluator.route_cost(route)
        rows.append({
            "Iteration": int(item.get("iteration", len(rows) + 1)),
            "Best Distance": distance,
            "Best Cost": cost,
            "Best Objective Value": cost if objective == "Minimise Cost" else distance,
        })
    return rows


def run_one_algorithm(name, evaluator, objective, params, seed):
    """Run one selected algorithm and return a shared result dictionary."""
    random.seed(seed)
    function = route_objective(evaluator, objective)
    total_stops = len(evaluator.stores)
    started = time.perf_counter()
    try:
        if name == "Genetic Algorithm":
            route, value, history = genetic_algorithm(
                function, total_stops, 0, evaluator.distance_matrix,
                population_size=params["ga_population"],
                generations=params["ga_generations"],
                mutation_rate=params["ga_mutation"],
                crossover_rate=params["ga_crossover"],
            )
        elif name == "Ant Colony Optimisation":
            route, value, history = ant_colony_optimisation(
                function, total_stops, 0, evaluator.distance_matrix,
                number_of_ants=params["aco_ants"],
                iterations=params["aco_iterations"],
                alpha=params["aco_alpha"],
                beta=params["aco_beta"],
                evaporation_rate=params["aco_evaporation"],
                pheromone_strength=params["aco_pheromone"],
            )
        elif name == "Forest-inspired Algorithm":
            route, value, history = forest_algorithm(
                function, total_stops, 0, evaluator.distance_matrix,
                forest_size=params["forest_size"],
                iterations=params["forest_iterations"],
            )
        elif name == "Brute Force":
            store_stop_count = total_stops - 1
            if store_stop_count > BRUTE_FORCE_SAFE_STORE_LIMIT:
                return {
                    "Algorithm": name,
                    "Short": SHORT[name],
                    "Status": f"Brute force skipped because this scenario has {store_stop_count} stores; the exact-check limit is {BRUTE_FORCE_SAFE_STORE_LIMIT}.",
                    "route": [],
                    "history": [],
                }
            route, value, history = brute_force(function, total_stops, 0, evaluator.distance_matrix)
        elif name == "Nearest Neighbour":
            route = nearest_neighbour_route(evaluator)
            value = function(route)
            history = [{"iteration": 1, "objective_value": value, "route": route}]
        elif name == "Original Order":
            route = original_order_route(evaluator)
            value = function(route)
            history = [{"iteration": 1, "objective_value": value, "route": route}]
        else:
            raise ValueError(name)
    except Exception as exc:
        return {
            "Algorithm": name,
            "Short": SHORT.get(name, name),
            "Status": f"Error: {exc}",
            "route": [],
            "history": [],
        }

    runtime = time.perf_counter() - started
    distance = evaluator.route_distance(route) if route else None
    cost = evaluator.route_cost(route) if route else None
    objective_value = cost if objective == "Minimise Cost" else distance
    return {
        "Algorithm": name,
        "Short": SHORT.get(name, name),
        "Objective Value": objective_value,
        "Distance km": distance,
        "Cost GBP": cost,
        "Runtime s": runtime,
        "Number of Stops": max(0, total_stops - 1),
        "Stores Represented": sum(store.store_count for store in evaluator.stores[1:]),
        "Status": "OK - Exact check for small scenario" if name == "Brute Force" else "OK",
        "route": route,
        "history": enrich_history(history, evaluator, objective),
    }


def run_trials(algorithms, evaluator, objective, params, seed, trials):
    results = []
    for algorithm in algorithms:
        for trial in range(trials):
            trial_seed = seed + trial
            result = run_one_algorithm(algorithm, evaluator, objective, params, trial_seed)
            result["Trial"] = trial + 1
            result["Seed"] = trial_seed
            results.append(result)
    return results


def aggregate(results):
    """Summarise trial results without changing the underlying best route data."""
    rows = []
    for algorithm in sorted({result["Algorithm"] for result in results}):
        subset = [
            result
            for result in results
            if result["Algorithm"] == algorithm and result.get("Distance km") is not None
        ]
        if not subset:
            rows.append({
                "Algorithm": algorithm,
                "Short": SHORT.get(algorithm, algorithm),
                "Status": next(
                    (
                        result.get("Status")
                        for result in results
                        if result["Algorithm"] == algorithm
                    ),
                    "No result",
                ),
            })
            continue
        distances = [r["Distance km"] for r in subset]
        costs = [r["Cost GBP"] for r in subset]
        runtimes = [r["Runtime s"] for r in subset]
        best = min(subset, key=lambda r: r["Objective Value"])
        rows.append({
            "Algorithm": algorithm,
            "Short": SHORT.get(algorithm, algorithm),
            "Objective Value": best["Objective Value"],
            "Distance km": best["Distance km"],
            "Cost GBP": best["Cost GBP"],
            "Runtime s": mean(runtimes),
            "Number of Stops": best["Number of Stops"],
            "Best Distance": min(distances),
            "Mean Distance": mean(distances),
            "Worst Distance": max(distances),
            "Distance Std Dev": pstdev(distances) if len(distances) > 1 else 0,
            "Best Cost": min(costs),
            "Mean Cost": mean(costs),
            "Worst Cost": max(costs),
            "Cost Std Dev": pstdev(costs) if len(costs) > 1 else 0,
            "Mean Runtime": mean(runtimes),
            "Trials": len(subset),
            "Status": "OK",
            "_best": best,
        })
    valid = [row for row in rows if row.get("Objective Value") is not None]
    recommended = min(valid, key=lambda row: row["Objective Value"]) if valid else None
    return rows, recommended


def normalize_lower(values):
    """Normalise values where smaller numbers should receive higher scores."""
    valid = [value for value in values if value is not None]
    if not valid:
        return [0.0 for _ in values]
    low, high = min(valid), max(valid)
    if high == low:
        return [1.0 if value is not None else 0.0 for value in values]
    return [0.0 if value is None else 1 - ((value - low) / (high - low)) for value in values]


def recommendation_rows(summary_rows):
    """Create a weighted score used for the dashboard's recommendation panel."""
    valid = [row.copy() for row in summary_rows if row.get("Distance km") is not None]
    if not valid:
        return [], None, {}
    distance_scores = normalize_lower([row.get("Distance km") for row in valid])
    cost_scores = normalize_lower([row.get("Cost GBP") for row in valid])
    runtime_scores = normalize_lower([row.get("Runtime s") or row.get("Mean Runtime") for row in valid])
    stability_scores = normalize_lower([row.get("Distance Std Dev", 0) for row in valid])
    for row, d_score, c_score, r_score, s_score in zip(
        valid,
        distance_scores,
        cost_scores,
        runtime_scores,
        stability_scores,
    ):
        row["Recommendation Score"] = (
            (d_score * 0.40)
            + (c_score * 0.25)
            + (r_score * 0.20)
            + (s_score * 0.15)
        )
    winners = {
        "Best distance": min(valid, key=lambda r: r.get("Distance km", float("inf"))),
        "Lowest cost": min(valid, key=lambda r: r.get("Cost GBP", float("inf"))),
        "Fastest runtime": min(valid, key=lambda r: r.get("Runtime s") or r.get("Mean Runtime") or float("inf")),
        "Most stable": min(valid, key=lambda r: r.get("Distance Std Dev", 0)),
        "Best trade-off": max(valid, key=lambda r: r.get("Recommendation Score", 0)),
    }
    return valid, winners["Best trade-off"], winners


def best_bio_inspired(scored_rows):
    bio_names = {"Genetic Algorithm", "Ant Colony Optimisation", "Forest-inspired Algorithm"}
    bio_rows = [row for row in scored_rows if row.get("Algorithm") in bio_names]
    if not bio_rows:
        return None
    return max(bio_rows, key=lambda row: row.get("Recommendation Score", 0))


def next_best_row(summary_rows, best_result):
    if not best_result:
        return None
    best_algorithm = best_result.get("Algorithm")
    valid_rows = [
        row for row in summary_rows
        if row.get("Objective Value") is not None and row.get("Algorithm") != best_algorithm
    ]
    if not valid_rows:
        return None
    return min(valid_rows, key=lambda row: row.get("Objective Value", float("inf")))


def commercial_decision_html(emirate, objective, hub, stores, best_result, second_result, winners, total_store_count):
    if not best_result:
        return """
        <div class="business-card">
          <div class="business-eyebrow">Commercial decision view</div>
          <div class="business-title">Run optimisation to see the best route and algorithm.</div>
          <div class="business-copy">The dashboard will compare algorithms using the same delivery area, hub, distance matrix, and cost formula, then show the recommended method for the selected scenario.</div>
        </div>
        """

    best_algorithm = html.escape(str(best_result.get("Algorithm", "N/A")))
    objective_label = "lowest estimated delivery cost" if objective == "Minimise Cost" else "shortest estimated delivery distance"
    objective_value = best_result.get("Objective Value")
    gap_text = "Only one valid algorithm result is available."
    if second_result and objective_value is not None and second_result.get("Objective Value") is not None:
        gap_value = second_result["Objective Value"] - objective_value
        if objective == "Minimise Cost":
            gap_text = f"Beats the next best result by {fmt_gbp(max(gap_value, 0))}."
        else:
            gap_text = f"Beats the next best result by {fmt_km(max(gap_value, 0))}."

    best_distance_name = html.escape(str(winners.get("Best distance", {}).get("Algorithm", "N/A"))) if winners else "N/A"
    best_cost_name = html.escape(str(winners.get("Lowest cost", {}).get("Algorithm", "N/A"))) if winners else "N/A"
    fastest_name = html.escape(str(winners.get("Fastest runtime", {}).get("Algorithm", "N/A"))) if winners else "N/A"
    hub_label = html.escape(display_hub_name(hub.name))
    hub_full = html.escape(hub.name)
    emirate_label = html.escape(str(emirate))
    objective_clean = html.escape(str(objective))

    return f"""
    <div class="business-card">
      <div class="business-grid">
        <div class="business-main">
          <div class="business-eyebrow">Recommended commercial decision</div>
          <div class="business-title">Use {best_algorithm} for {emirate_label}</div>
          <div class="business-copy">
            This method is recommended because it produced the {objective_label} for the selected area, hub, dataset, and parameter settings. {gap_text}
          </div>
          <div class="business-tags">
            <span>{objective_clean}</span>
            <span>{hub_label}</span>
            <span>{len(stores)} route stops</span>
            <span>{total_store_count} stores represented</span>
          </div>
        </div>
        <div class="business-metrics">
          <div class="business-metric"><span>Total distance</span><b>{fmt_km(best_result.get("Distance km"))}</b></div>
          <div class="business-metric"><span>Estimated cost</span><b>{fmt_gbp(best_result.get("Cost GBP"))}</b></div>
          <div class="business-metric"><span>Runtime</span><b>{fmt_s(best_result.get("Runtime s"))}</b></div>
          <div class="business-metric"><span>Assigned hub</span><b>{hub_label}</b><small>{hub_full}</small></div>
        </div>
      </div>
      <div class="business-benefits">
        <div><b>What the company gains</b><span>Lower travel effort, clear dispatch sequence, estimated cost visibility, and repeatable evidence for route decisions.</span></div>
        <div><b>Best route evidence</b><span>Distance winner: {best_distance_name}. Cost winner: {best_cost_name}. Fastest runtime: {fastest_name}.</span></div>
        <div><b>Simple workflow</b><span>Select area and objective, run optimisation, review the recommendation, route map, ranked table, and exportable evidence.</span></div>
      </div>
    </div>
    """


def convergence_summary(best_result):
    history = (best_result or {}).get("history", []) or []
    valid_history = [point for point in history if point.get("Best Objective Value") is not None]
    if len(valid_history) < 2:
        return None, None

    first_value = valid_history[0]["Best Objective Value"]
    final_value = valid_history[-1]["Best Objective Value"]
    improvement_pct = None if first_value in (None, 0) else ((first_value - final_value) / abs(first_value)) * 100

    speed_iteration = None
    threshold = final_value * 1.01
    for point in valid_history:
        if point["Best Objective Value"] <= threshold:
            speed_iteration = point.get("Iteration")
            break
    return speed_iteration, improvement_pct


def build_comparison_dataframe(summary_rows):
    valid_rows = [row for row in summary_rows if row.get("Objective Value") is not None]
    if not valid_rows:
        return pd.DataFrame()

    brute_force = next((row for row in valid_rows if row.get("Algorithm") == "Brute Force" and row.get("Distance km") is not None), None)
    original = next((row for row in valid_rows if row.get("Algorithm") == "Original Order" and row.get("Distance km") is not None), None)
    nearest = next((row for row in valid_rows if row.get("Algorithm") == "Nearest Neighbour" and row.get("Distance km") is not None), None)
    rows = []

    for row in valid_rows:
        output = {key: value for key, value in row.items() if not key.startswith("_")}
        stops = max(float(row.get("Number of Stops") or 0), 1.0)
        distance = row.get("Distance km")
        cost = row.get("Cost GBP")
        runtime = row.get("Runtime s")
        mean_distance = row.get("Mean Distance")
        distance_std = row.get("Distance Std Dev")
        mean_cost = row.get("Mean Cost")
        cost_std = row.get("Cost Std Dev")
        best_distance = row.get("Best Distance")
        worst_distance = row.get("Worst Distance")
        best_cost = row.get("Best Cost")
        worst_cost = row.get("Worst Cost")

        output["Distance per Stop km"] = None if distance is None else distance / stops
        output["Cost per Stop GBP"] = None if cost is None else cost / stops
        output["Runtime per Stop s"] = None if runtime is None else runtime / stops
        output["Distance CV %"] = None if not mean_distance else (distance_std or 0) / mean_distance * 100
        output["Cost CV %"] = None if not mean_cost else (cost_std or 0) / mean_cost * 100
        output["Distance Spread km"] = None if best_distance is None or worst_distance is None else worst_distance - best_distance
        output["Cost Spread GBP"] = None if best_cost is None or worst_cost is None else worst_cost - best_cost

        speed_iteration, improvement_pct = convergence_summary(row.get("_best"))
        output["Convergence Speed Iteration"] = speed_iteration
        output["Final Improvement %"] = improvement_pct

        output["Gap to Brute Force Optimal %"] = (
            ((distance - brute_force["Distance km"]) / max(brute_force["Distance km"], 0.001)) * 100
            if brute_force and row.get("Algorithm") != "Brute Force" and distance is not None
            else None
        )
        output["Improvement Over Original %"] = (
            ((original["Distance km"] - distance) / max(original["Distance km"], 0.001)) * 100
            if original and row.get("Algorithm") != "Original Order" and distance is not None
            else None
        )
        output["Improvement Over NN %"] = (
            ((nearest["Distance km"] - distance) / max(nearest["Distance km"], 0.001)) * 100
            if nearest and row.get("Algorithm") != "Nearest Neighbour" and distance is not None
            else None
        )
        rows.append(output)
    return pd.DataFrame(rows)


def scenario_validity_note(store_count):
    if store_count >= 20:
        return (
            "Strong comparison scenario",
            "This emirate has enough stops for route complexity to matter, so differences between Genetic Algorithm, Ant Colony Optimisation, and Forest-inspired search are meaningful dissertation evidence.",
        )
    if store_count >= 8:
        return (
            "Moderate comparison scenario",
            "This emirate can show algorithm behaviour, but small performance gaps should be interpreted carefully because the route search space is still limited.",
        )
    return (
        "Small scenario caution",
        "This emirate is useful for demonstrating hub assignment and route display, but it is too small to strongly prove that one bio-inspired algorithm is better than another.",
    )


def factorial_rows(max_stops=15):
    status_for = lambda stops: "Exact-check safe" if stops <= BRUTE_FORCE_SAFE_STORE_LIMIT else "Skipped in dashboard" if stops <= 12 else "Not feasible"
    return pd.DataFrame([
        {"Stops": stops, "Possible routes": math.factorial(stops), "Status": status_for(stops)}
        for stops in [5, 7, 8, 9, 10, 12, 15]
        if stops <= max_stops
    ])


def chart_theme():
    chart_text = "#F8FAFC" if st.session_state.get("_theme") == "Dark Mode" else "#101828"
    grid = "#344054" if st.session_state.get("_theme") == "Dark Mode" else "#D8DEE8"
    bg = "#182230" if st.session_state.get("_theme") == "Dark Mode" else "#FFFFFF"
    return chart_text, grid, bg


def evidence_metric_chart(df, metric, title, key, horizontal=False):
    if df.empty or metric not in df:
        st.info(f"No {metric.lower()} data available for this chart.")
        return
    chart_text, grid, bg = chart_theme()
    clean = df.dropna(subset=[metric]).copy()
    if clean.empty:
        st.info(f"No {metric.lower()} data available for this chart.")
        return
    values = clean[metric].astype(float).tolist()
    min_value = min(values)
    max_value = max(values)
    close_results = max_value > 0 and ((max_value - min_value) / max_value) < 0.03 and len(values) > 1
    display_title = f"{title} (zoomed)" if close_results and not horizontal else title
    if horizontal:
        fig = px.bar(clean.sort_values(metric), x=metric, y="Algorithm", orientation="h", color="Algorithm", color_discrete_map=CHART_COLOR_MAP, title=display_title, text=metric)
    else:
        fig = px.bar(clean, x="Algorithm", y=metric, color="Algorithm", color_discrete_map=CHART_COLOR_MAP, title=display_title, text=metric)
    if metric in {"Runtime s", "Weighted Recommendation Score", "Distance Std Dev"}:
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
    else:
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    y_axis = dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, color=chart_text, tickfont=dict(color=chart_text), title_font=dict(color=chart_text))
    if close_results and not horizontal:
        padding = max((max_value - min_value) * 0.35, max_value * 0.002, 0.01)
        y_axis["range"] = [max(0, min_value - padding), max_value + padding]
    fig.update_layout(
        height=MAIN_CHART_HEIGHT_PX,
        margin=dict(l=10, r=24, t=38, b=24),
        showlegend=False,
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(color=chart_text),
        title_font=dict(color=chart_text),
        hoverlabel=dict(bgcolor="#101828", font_color="#F8FAFC", bordercolor="#00A862"),
        xaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, color=chart_text, tickfont=dict(color=chart_text), title_font=dict(color=chart_text)),
        yaxis=y_axis,
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    if close_results and not horizontal:
        st.caption("Values are very close for this scenario, so this chart uses a zoomed y-axis and value labels to make small differences visible.")


def interpretation(text):
    st.markdown(f'<div class="interpretation">{text}</div>', unsafe_allow_html=True)


def parameter_justification_table(params):
    return pd.DataFrame([
        {"Algorithm": "Genetic Algorithm", "Parameter": "Population size", "Current value": params["ga_population"], "Justification": "Controls candidate route diversity. Larger values explore more routes but increase runtime."},
        {"Algorithm": "Genetic Algorithm", "Parameter": "Generations", "Current value": params["ga_generations"], "Justification": "Controls how long the search improves. More generations can improve route quality but may slow the dashboard."},
        {"Algorithm": "Genetic Algorithm", "Parameter": "Mutation rate", "Current value": params["ga_mutation"], "Justification": "Maintains exploration and reduces premature convergence. Very high values can make the search unstable."},
        {"Algorithm": "Genetic Algorithm", "Parameter": "Crossover rate", "Current value": params["ga_crossover"], "Justification": "Controls how often parent routes combine, helping stronger route patterns pass into later generations."},
        {"Algorithm": "Ant Colony Optimisation", "Parameter": "Number of ants", "Current value": params["aco_ants"], "Justification": "Controls how many routes are sampled per iteration. More ants improve coverage but increase runtime."},
        {"Algorithm": "Ant Colony Optimisation", "Parameter": "Iterations", "Current value": params["aco_iterations"], "Justification": "Controls repeated pheromone learning. More iterations can improve results but require more computation."},
        {"Algorithm": "Ant Colony Optimisation", "Parameter": "Alpha", "Current value": params["aco_alpha"], "Justification": "Controls pheromone influence, favouring route patterns learned from previous strong solutions."},
        {"Algorithm": "Ant Colony Optimisation", "Parameter": "Beta", "Current value": params["aco_beta"], "Justification": "Controls distance visibility, favouring shorter local moves when higher."},
        {"Algorithm": "Ant Colony Optimisation", "Parameter": "Evaporation rate", "Current value": params["aco_evaporation"], "Justification": "Controls how quickly old route information fades, balancing exploration and exploitation."},
        {"Algorithm": "Forest-inspired Algorithm", "Parameter": "Forest size", "Current value": params["forest_size"], "Justification": "Controls the number of candidate routes kept in the search population."},
        {"Algorithm": "Forest-inspired Algorithm", "Parameter": "Iterations", "Current value": params["forest_iterations"], "Justification": "Controls how many improvement cycles are attempted."},
    ])


def build_report_text(
    scenario_dataset,
    emirate,
    objective,
    route_mode,
    hub,
    stores,
    summary_rows,
    recommended_row,
    winners,
):
    lines = [
        "Starbucks Delivery Route Optimisation - Evidence Report",
        "",
        f"Scenario: {scenario_dataset}",
        f"Selected area: {emirate}",
        f"Objective: {objective}",
        f"Route mode: {route_mode}",
        f"Assigned hub: {hub.name}",
        f"Stops: {len(stores)}",
        f"Stores represented: {sum(store.store_count for store in stores)}",
        "",
        "Decision story",
        f"Recommended algorithm: {recommended_row['Algorithm'] if recommended_row else 'N/A'}",
        "The recommendation is based on weighted evidence: distance, cost, runtime, and stability. It is empirically suitable for the selected dataset, not globally optimal.",
        "",
        "Evidence winners",
    ]
    if winners:
        for label, row in winners.items():
            lines.append(f"- {label}: {row['Algorithm']}")
    lines.extend(["", "Algorithm results"])
    for row in summary_rows:
        lines.append(
            f"- {row['Algorithm']}: distance={fmt_km(row.get('Distance km'))}, "
            f"cost={fmt_gbp(row.get('Cost GBP'))}, runtime={fmt_s(row.get('Runtime s') or row.get('Mean Runtime'))}, "
            f"status={row.get('Status', 'OK')}"
        )
    lines.extend([
        "",
        "Parameter justification",
        "Parameters are empirically tuned by checking route quality, runtime, convergence, and stability across comparable scenarios.",
    ])
    return "\n".join(lines)


def render_kpis(items):
    for start in range(0, len(items), 4):
        columns = st.columns(4)
        for column, (icon, label, value, note) in zip(columns, items[start:start + 4]):
            with column:
                st.markdown(
                    f"""
                    <div class="kpi-card" title="{note}">
                      <div class="kpi-icon">{icon}</div>
                      <div>
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-value">{value}</div>
                        <div class="kpi-note">{note}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def build_algorithm_detail_rows(summary_rows, route_stores):
    detail_rows = []
    for row in summary_rows:
        best = row.get("_best")
        preview = "N/A"
        if best and best.get("route"):
            names = [
                route_stores[idx].name
                for idx in best["route"][:6]
                if isinstance(idx, int) and 0 <= idx < len(route_stores)
            ]
            preview = " -> ".join(names) if names else "N/A"
        detail_rows.append({
            "Algorithm": row["Algorithm"],
            "Objective Value": row.get("Objective Value"),
            "Distance km": row.get("Distance km"),
            "Cost GBP": row.get("Cost GBP"),
            "Runtime s": row.get("Runtime s") or row.get("Mean Runtime"),
            "Stops": row.get("Number of Stops"),
            "Status": row.get("Status", "OK"),
            "Route Preview": preview,
        })
    return detail_rows


def build_trial_summary_rows(summary_rows):
    rows = []
    for row in summary_rows:
        if row.get("Objective Value") is None:
            continue
        rows.append({
            "Algorithm": row["Algorithm"],
            "Trials": row.get("Trials", 1),
            "Best distance km": row.get("Best Distance"),
            "Mean distance km": row.get("Mean Distance"),
            "Worst distance km": row.get("Worst Distance"),
            "Distance SD km": row.get("Distance Std Dev"),
            "Mean cost GBP": row.get("Mean Cost"),
            "Cost SD GBP": row.get("Cost Std Dev"),
            "Mean runtime s": row.get("Mean Runtime"),
            "Valid runs": row.get("Trials", 1),
        })
    return rows


def build_trial_export_rows(results, route_stores):
    rows = []
    for result in results:
        route_names = [
            route_stores[idx].name
            for idx in result.get("route", [])
            if isinstance(idx, int) and 0 <= idx < len(route_stores)
        ]
        rows.append({
            "Algorithm": result.get("Algorithm"),
            "Trial": result.get("Trial"),
            "Seed": result.get("Seed"),
            "Objective Value": result.get("Objective Value"),
            "Distance km": result.get("Distance km"),
            "Cost GBP": result.get("Cost GBP"),
            "Runtime s": result.get("Runtime s"),
            "Stops": result.get("Number of Stops"),
            "Status": result.get("Status", "OK"),
            "Route": " -> ".join(route_names),
        })
    return rows


def sidebar_metric(label, value):
    return f'<div class="sidebar-metric"><div class="sidebar-metric-label">{label}</div><div class="sidebar-metric-value">{value}</div></div>'


def make_route_table(route_stores, route, hub_name):
    rows = []
    valid_route = [idx for idx in (route or []) if isinstance(idx, int) and 0 <= idx < len(route_stores)]
    previous = None
    stop_number = 0
    for idx in valid_route:
        store = route_stores[idx]
        if idx == 0 and store.store_count == 0:
            rows.append({"Stop number": "Hub", "Location/store name": store.name, "Emirate": store.emirate, "Area": store.area, "Assigned hub": hub_name, "Distance from previous stop km": "-", "Stores represented": "-"})
        else:
            stop_number += 1
            leg = haversine_distance(route_stores[previous].lat, route_stores[previous].lon, store.lat, store.lon) if previous is not None else None
            rows.append({"Stop number": str(stop_number), "Location/store name": store.name, "Emirate": store.emirate, "Area": store.area, "Assigned hub": hub_name, "Distance from previous stop km": "-" if leg is None else f"{leg:.2f}", "Stores represented": str(store.store_count)})
        previous = idx
    if previous is not None:
        hub = route_stores[0]
        leg = haversine_distance(route_stores[previous].lat, route_stores[previous].lon, hub.lat, hub.lon)
        rows.append({"Stop number": "Return", "Location/store name": hub.name, "Emirate": hub.emirate, "Area": hub.area, "Assigned hub": hub_name, "Distance from previous stop km": f"{leg:.2f}", "Stores represented": "-"})
    return pd.DataFrame(rows, columns=["Stop number", "Location/store name", "Emirate", "Area", "Assigned hub", "Distance from previous stop km", "Stores represented"])


def make_map(route_stores, route, hub, emirate):
    valid_route = [idx for idx in (route or []) if isinstance(idx, int) and 0 <= idx < len(route_stores)]
    stop_indices = [idx for idx in valid_route if not (idx == 0 and route_stores[idx].store_count == 0)]
    points = [(hub.lat, hub.lon)] + [(route_stores[idx].lat, route_stores[idx].lon) for idx in stop_indices] + [(hub.lat, hub.lon)]
    centre = [sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)]
    route_map = folium.Map(location=centre, zoom_start=10, tiles=None, control_scale=True, zoom_control=True)
    folium.TileLayer("CartoDB positron", name="Clean map", control=False).add_to(route_map)
    if hasattr(plugins, "Fullscreen"):
        plugins.Fullscreen(position="topright", title="Full screen map", title_cancel="Exit full screen").add_to(route_map)
    hub_html = (
        '<div style="background:#00754A;color:white;border-radius:18px;padding:7px 10px;'
        'font-size:13px;font-weight:900;border:3px solid white;box-shadow:0 8px 18px rgba(0,0,0,.25);'
        'white-space:nowrap;">HUB</div>'
    )
    folium.Marker(
        [hub.lat, hub.lon],
        tooltip=f"{display_hub_name(hub.name)} - regional hub",
        popup=f"<b>{hub.name}</b><br>Assigned hub for {emirate}<br>{hub.area}<br>Route starts and ends here.",
        icon=folium.DivIcon(html=hub_html, icon_size=(64, 30), icon_anchor=(32, 15)),
    ).add_to(route_map)
    number = 0
    show_place_labels = len(stop_indices) <= MAP_NAME_LABEL_LIMIT
    for idx in stop_indices:
        store = route_stores[idx]
        number += 1
        store_name = html.escape(str(store.name))
        compact_name = html.escape(map_place_label(store.name))
        if show_place_labels:
            marker_html = (
                '<div style="display:flex;align-items:center;gap:5px;'
                'transform:translate(-11px,-11px);white-space:nowrap;">'
                f'<span style="background:#00A862;color:white;border-radius:50%;width:22px;height:22px;'
                f'text-align:center;line-height:22px;font-size:11px;font-weight:900;border:2px solid white;'
                f'box-shadow:0 4px 12px rgba(0,0,0,.25);flex:0 0 auto;">{number}</span>'
                f'<span style="background:white;color:#101828;border:1px solid #D0D5DD;border-radius:999px;'
                f'padding:3px 7px;font-size:10px;font-weight:800;box-shadow:0 5px 14px rgba(16,24,40,.16);">{compact_name}</span>'
                '</div>'
            )
            icon_size = (190, 28)
            icon_anchor = (11, 11)
        else:
            marker_html = f'<div style="background:#00A862;color:white;border-radius:50%;width:22px;height:22px;text-align:center;line-height:22px;font-size:11px;font-weight:900;border:2px solid white;box-shadow:0 4px 12px rgba(0,0,0,.25);">{number}</div>'
            icon_size = (22, 22)
            icon_anchor = (11, 11)
        folium.Marker(
            [store.lat, store.lon],
            tooltip=f"Stop {number}: {store.name}",
            popup=f"<b>Stop {number}: {store_name}</b><br>Emirate: {html.escape(str(store.emirate))}<br>Area: {html.escape(str(store.area))}<br>Route order: {number}<br>Assigned hub: {html.escape(str(hub.name))}<br>Stores represented: {store.store_count}",
            icon=folium.DivIcon(html=marker_html, icon_size=icon_size, icon_anchor=icon_anchor),
        ).add_to(route_map)
    route_line = folium.PolyLine(
        points,
        color="#00754A",
        weight=4,
        opacity=0.82,
        tooltip="Optimised stop sequence",
    ).add_to(route_map)
    if len(points) > 2:
        legs = [
            (haversine_distance(start[0], start[1], end[0], end[1]), start, end)
            for start, end in zip(points[:-1], points[1:])
        ]
        longest_distance, longest_start, longest_end = max(legs, key=lambda item: item[0])
        midpoint = [
            (longest_start[0] + longest_end[0]) / 2,
            (longest_start[1] + longest_end[1]) / 2,
        ]
        longest_html = (
            '<div style="background:#FFF7ED;color:#9A3412;border:1px solid #FDBA74;'
            'border-radius:999px;padding:4px 8px;font-size:10px;font-weight:800;'
            'box-shadow:0 6px 14px rgba(0,0,0,.18);white-space:nowrap;">'
            f'Longest leg {longest_distance:.1f} km</div>'
        )
        folium.Marker(
            midpoint,
            tooltip=f"Longest point-to-point leg: {longest_distance:.2f} km",
            icon=folium.DivIcon(html=longest_html, icon_size=(116, 22), icon_anchor=(58, 11)),
        ).add_to(route_map)
    legend = f"""
    <div style="position:fixed;bottom:22px;left:22px;z-index:9999;background:white;border:1px solid #D0D5DD;border-radius:10px;padding:10px 12px;font-size:12px;color:#101828;box-shadow:0 8px 22px rgba(16,24,40,.18);">
      <div style="font-weight:900;margin-bottom:6px;">Route legend</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#00754A;border-radius:4px;margin-right:6px;"></span>{display_hub_name(hub.name)}</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#00A862;border-radius:50%;margin-right:6px;"></span>Numbered Starbucks stops</div>
      <div><span style="display:inline-block;width:28px;height:14px;background:white;border:1px solid #D0D5DD;border-radius:999px;margin-right:6px;"></span>Store name labels on compact routes</div>
      <div><span style="display:inline-block;width:22px;height:4px;background:#00754A;margin-right:6px;"></span>Optimised stop sequence</div>
      <div><span style="display:inline-block;width:12px;height:12px;background:#FFF7ED;border:1px solid #FDBA74;border-radius:6px;margin-right:6px;"></span>Longest leg label</div>
    </div>
    """
    route_map.get_root().html.add_child(folium.Element(legend))
    route_map.fit_bounds(points, padding=(70, 70), max_zoom=10)
    return route_map


def grouped_chart(df):
    chart_text, grid, bg = chart_theme()
    chart_df = df[["Algorithm", "Distance km", "Cost GBP", "Number of Stops"]].rename(columns={"Number of Stops": "Route Stops"})
    fig = go.Figure()
    fig.add_bar(x=chart_df["Algorithm"], y=chart_df["Distance km"], name="Total Distance (km)", marker_color="#00754A")
    fig.add_bar(x=chart_df["Algorithm"], y=chart_df["Cost GBP"], name="Total Cost (GBP)", marker_color="#00A862")
    fig.add_bar(x=chart_df["Algorithm"], y=chart_df["Route Stops"], name="Route Stops", marker_color="#D6A85A")
    fig.update_layout(
        barmode="group",
        height=MAIN_CHART_HEIGHT_PX,
        margin=dict(l=10, r=18, t=38, b=24),
        title="Algorithm Comparison",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(color=chart_text),
        title_font=dict(color=chart_text),
        hoverlabel=dict(bgcolor="#101828", font_color="#F8FAFC", bordercolor="#00A862"),
        xaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, color=chart_text, tickfont=dict(color=chart_text), title_font=dict(color=chart_text)),
        yaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, color=chart_text, tickfont=dict(color=chart_text), title_font=dict(color=chart_text)),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", key="overview_algorithm_comparison", config={"displayModeBar": False})


def ranked_results_chart(df, objective, key):
    if df.empty or "Objective Value" not in df:
        st.info("Run optimisation to view ranked algorithm results.")
        return
    clean = df.dropna(subset=["Objective Value"]).copy()
    if clean.empty:
        st.info("No ranked results are available for the selected scenario.")
        return
    clean = clean.sort_values("Objective Value", ascending=True)
    chart_text, grid, bg = chart_theme()
    colors = [CHART_COLOR_MAP.get(name, "#00754A") for name in clean["Algorithm"]]
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    bars = ax.barh(clean["Algorithm"], clean["Objective Value"], color=colors, height=0.58)
    ax.invert_yaxis()
    ax.set_xlabel(objective, color=chart_text, labelpad=10)
    ax.tick_params(colors=chart_text, labelsize=10)
    ax.grid(axis="x", color=grid, linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(grid)
    max_value = max(clean["Objective Value"].max(), 1)
    for bar, value in zip(bars, clean["Objective Value"]):
        ax.text(value + max_value * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", ha="left", color=chart_text, fontsize=10, fontweight="bold")
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, clear_figure=True)


def metric_strip_chart(df, key):
    if df.empty:
        st.info("Run optimisation to view metric comparison.")
        return
    chart_text, grid, bg = chart_theme()
    metrics = [
        ("Distance km", "Distance km"),
        ("Cost GBP", "Cost GBP"),
        ("Runtime s", "Runtime s"),
    ]
    rows = []
    for _, row in df.iterrows():
        for source, label in metrics:
            if pd.notna(row.get(source)):
                rows.append({"Algorithm": row["Algorithm"], "Metric": label, "Value": row[source]})
    metric_df = pd.DataFrame(rows)
    if metric_df.empty:
        st.info("No metric comparison data is available.")
        return
    algorithms = list(df["Algorithm"])
    fig, axes = plt.subplots(1, 3, figsize=(WIDE_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    if len(metrics) == 1:
        axes = [axes]
    for ax, (source, label) in zip(axes, metrics):
        plot_df = df[["Algorithm", source]].dropna().copy()
        plot_df = plot_df.sort_values(source, ascending=True)
        colors = [CHART_COLOR_MAP.get(name, "#00754A") for name in plot_df["Algorithm"]]
        bars = ax.barh(plot_df["Algorithm"], plot_df[source], color=colors, height=0.55)
        ax.set_title(label, color=chart_text, fontsize=11, fontweight="bold", pad=10)
        ax.set_facecolor(bg)
        ax.grid(axis="x", color=grid, linewidth=0.8, alpha=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(colors=chart_text, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(grid)
        max_value = max(plot_df[source].max(), 1)
        for bar, value in zip(bars, plot_df[source]):
            ax.text(value + max_value * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", ha="left", color=chart_text, fontsize=8.5)
    fig.tight_layout(pad=1.4, w_pad=2.0)
    st.pyplot(fig, clear_figure=True)


def distance_cost_static_chart(df, key):
    scatter = df.dropna(subset=["Distance km", "Cost GBP"]) if not df.empty else pd.DataFrame()
    if scatter.empty:
        st.info("No distance/cost data available.")
        return
    chart_text, grid, bg = chart_theme()
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    for _, row in scatter.iterrows():
        algorithm = row["Algorithm"]
        ax.scatter(
            row["Distance km"],
            row["Cost GBP"],
            s=max(float(row.get("Runtime s") or 0.05) * 180, 80),
            color=CHART_COLOR_MAP.get(algorithm, "#00754A"),
            edgecolor="white",
            linewidth=1.2,
            alpha=0.92,
            label=algorithm,
        )
        ax.annotate(algorithm, (row["Distance km"], row["Cost GBP"]), xytext=(7, 6), textcoords="offset points", color=chart_text, fontsize=9, fontweight="bold")
    ax.set_xlabel("Distance km", color=chart_text, labelpad=10)
    ax.set_ylabel("Cost GBP", color=chart_text, labelpad=10)
    ax.grid(True, color=grid, linewidth=0.8, alpha=0.65)
    ax.tick_params(colors=chart_text)
    for spine in ax.spines.values():
        spine.set_color(grid)
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, clear_figure=True)


def runtime_quality_chart(df, objective, key):
    if df.empty:
        st.info("Run optimisation to view runtime versus route quality.")
        return
    y_metric = "Cost GBP" if objective == "Minimise Cost" else "Distance km"
    clean = df.dropna(subset=["Runtime s", y_metric]).copy()
    if clean.empty:
        st.info("No runtime/quality data is available for this scenario.")
        return
    chart_text, grid, bg = chart_theme()
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    for _, row in clean.iterrows():
        algorithm = row["Algorithm"]
        ax.scatter(
            row["Runtime s"],
            row[y_metric],
            s=120,
            color=CHART_COLOR_MAP.get(algorithm, "#00754A"),
            edgecolor="#FFFFFF",
            linewidth=1.2,
            alpha=0.94,
        )
        ax.annotate(algorithm, (row["Runtime s"], row[y_metric]), xytext=(7, 6), textcoords="offset points", color=chart_text, fontsize=9, fontweight="bold")
    ax.set_xlabel("Runtime s", color=chart_text, labelpad=10)
    ax.set_ylabel(y_metric, color=chart_text, labelpad=10)
    ax.grid(True, color=grid, linewidth=0.8, alpha=0.65)
    ax.tick_params(colors=chart_text)
    for spine in ax.spines.values():
        spine.set_color(grid)
    fig.tight_layout(pad=1.3)
    st.pyplot(fig, clear_figure=True)


def per_store_efficiency_chart(df, key):
    if df.empty:
        st.info("Run optimisation to view per-store efficiency.")
        return
    metric_rows = []
    for _, row in df.iterrows():
        for metric, label in [("Distance per Stop km", "Distance per store"), ("Cost per Stop GBP", "Cost per store")]:
            if pd.notna(row.get(metric)):
                metric_rows.append({"Algorithm": row["Algorithm"], "Metric": label, "Value": row[metric]})
    clean = pd.DataFrame(metric_rows)
    if clean.empty:
        st.info("No per-store metrics are available for this scenario.")
        return
    chart_text, grid, bg = chart_theme()
    pivot = clean.pivot_table(index="Algorithm", columns="Metric", values="Value", aggfunc="first").fillna(0)
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    pivot.plot(kind="bar", ax=ax, color=["#00754A", "#D6A85A"], width=0.72)
    ax.set_xlabel("")
    ax.set_ylabel("Per-store value", color=chart_text, labelpad=10)
    ax.tick_params(colors=chart_text, labelsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=chart_text, fontsize=9, loc="upper left")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", color=chart_text, fontsize=8, padding=2)
    for spine in ax.spines.values():
        spine.set_color(grid)
    fig.tight_layout(pad=1.3)
    st.pyplot(fig, clear_figure=True)


def stability_trials_chart(df, key):
    if df.empty:
        st.info("Run multiple trials to view stability.")
        return
    metric_rows = []
    for _, row in df.iterrows():
        for metric, label in [("Distance Std Dev", "Distance variation"), ("Cost Std Dev", "Cost variation")]:
            if pd.notna(row.get(metric)):
                metric_rows.append({"Algorithm": row["Algorithm"], "Metric": label, "Value": row[metric]})
    clean = pd.DataFrame(metric_rows)
    if clean.empty:
        st.info("No stability data is available for this scenario.")
        return
    if clean["Value"].fillna(0).sum() == 0:
        st.info("Stability evidence appears after running multiple trials with varied outcomes. The current run has no variation to plot.")
        table_columns = [column for column in ["Algorithm", "Distance Std Dev", "Cost Std Dev"] if column in df.columns]
        if table_columns:
            st.dataframe(df[table_columns], width="stretch", hide_index=True, height=180)
        return
    chart_text, grid, bg = chart_theme()
    pivot = clean.pivot_table(index="Algorithm", columns="Metric", values="Value", aggfunc="first").fillna(0)
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    pivot.plot(kind="bar", ax=ax, color=["#2EAADC", "#00A862"], width=0.72)
    ax.set_xlabel("")
    ax.set_ylabel("Standard deviation", color=chart_text, labelpad=10)
    ax.tick_params(colors=chart_text, labelsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=chart_text, fontsize=9, loc="upper left")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", color=chart_text, fontsize=8, padding=2)
    for spine in ax.spines.values():
        spine.set_color(grid)
    fig.tight_layout(pad=1.3)
    st.pyplot(fig, clear_figure=True)


@st.cache_data(show_spinner=False)
def cross_emirate_winner_data(objective, params_items, algorithm_names, seed):
    params = dict(params_items)
    rows = []
    for emirate_name, emirate_stores in EMIRATE_DATASETS.items():
        if emirate_name == "Abu Dhabi + Dubai":
            continue
        local_stores = valid_stores(emirate_stores)
        if not local_stores:
            rows.append({"Emirate": emirate_name, "Stores": 0, "Winner": "Data required", "Distance km": None, "Cost GBP": None, "Runtime s": None})
            continue
        local_hub = assigned_hub(emirate_name, "Auto Regional Hub", "Dubai Regional Warehouse")
        evaluator = RouteEvaluator([hub_stop(local_hub)] + local_stores)
        runnable = [name for name in algorithm_names if name != "Brute Force" or len(local_stores) <= BRUTE_FORCE_SAFE_STORE_LIMIT]
        if not runnable:
            rows.append({"Emirate": emirate_name, "Stores": len(local_stores), "Winner": "N/A", "Distance km": None, "Cost GBP": None, "Runtime s": None})
            continue
        trial_results = run_trials(runnable, evaluator, objective, params, seed, 1)
        summary_rows, recommended_row = aggregate(trial_results)
        if recommended_row and recommended_row.get("Distance km") is not None:
            rows.append({
                "Emirate": emirate_name,
                "Stores": len(local_stores),
                "Winner": recommended_row["Algorithm"],
                "Distance km": recommended_row.get("Distance km"),
                "Cost GBP": recommended_row.get("Cost GBP"),
                "Runtime s": recommended_row.get("Runtime s") or recommended_row.get("Mean Runtime"),
            })
        else:
            rows.append({"Emirate": emirate_name, "Stores": len(local_stores), "Winner": "No result", "Distance km": None, "Cost GBP": None, "Runtime s": None})
    return pd.DataFrame(rows)


def winner_by_emirate_chart(df, key):
    if df.empty or "Winner" not in df:
        st.info("No cross-emirate winner data is available. Select at least one algorithm and run optimisation to generate this comparison.")
        return
    clean = df[~df["Winner"].isin(["Data required", "N/A", "No result"])].copy()
    if clean.empty:
        st.info("No cross-emirate winner data is available for the current algorithm selection.")
        st.dataframe(df, width="stretch", hide_index=True, height=300)
        return
    chart_text, grid, bg = chart_theme()
    clean["Emirate"] = pd.Categorical(
        clean["Emirate"],
        categories=["Abu Dhabi", "Dubai", "Sharjah", "Ajman", "Ras Al Khaimah", "Fujairah", "Umm Al Quwain"],
        ordered=True,
    )
    clean = clean.sort_values("Emirate")
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    x_positions = list(range(len(clean)))
    point_colors = [CHART_COLOR_MAP.get(name, "#00754A") for name in clean["Winner"]]
    distances = pd.to_numeric(clean["Distance km"], errors="coerce").fillna(0.0)
    bars = ax.bar(x_positions, distances, color=point_colors, width=0.66, edgecolor=bg, linewidth=1.5, zorder=3)
    for bar, distance in zip(bars, distances):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{float(distance):.2f} km",
            ha="center",
            va="bottom",
            color=chart_text,
            fontsize=9,
            fontweight="bold",
        )

    legend_handles = []
    for algorithm_name in clean["Winner"].drop_duplicates():
        legend_handles.append(
            plt.Rectangle((0, 0), 1, 1, color=CHART_COLOR_MAP.get(algorithm_name, "#00754A"), label=algorithm_name)
        )
    ax.legend(handles=legend_handles, title="Winning algorithm", loc="upper right", frameon=False, labelcolor=chart_text)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(clean["Emirate"].astype(str), rotation=22, ha="right")
    ax.set_xlabel("Emirate", color=chart_text, labelpad=10)
    ax.set_ylabel("Winning route distance (km)", color=chart_text, labelpad=10)
    ax.tick_params(colors=chart_text, labelsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.8, alpha=0.55)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(grid)
    ax.set_xlim(-0.5, len(clean) - 0.5)
    ax.set_ylim(0, max(float(distances.max()) * 1.18, 1.0))
    fig.tight_layout(pad=1.6)
    st.pyplot(fig, clear_figure=True)
    st.dataframe(
        clean[["Emirate", "Stores", "Winner", "Distance km", "Cost GBP", "Runtime s"]],
        width="stretch",
        hide_index=True,
        height=310,
        column_config={
            "Emirate": st.column_config.TextColumn("Emirate", width="medium"),
            "Stores": st.column_config.NumberColumn("Stores", width="small", format="%d"),
            "Winner": st.column_config.TextColumn("Winning algorithm", width="large"),
            "Distance km": st.column_config.NumberColumn("Distance (km)", width="medium", format="%.2f"),
            "Cost GBP": st.column_config.NumberColumn("Cost (GBP)", width="medium", format="%.2f"),
            "Runtime s": st.column_config.NumberColumn("Runtime (s)", width="medium", format="%.3f"),
        },
    )
def evaluation_scorecard_chart(df, key):
    if df.empty:
        st.info("Run optimisation to view the evaluation scorecard.")
        return
    metric_specs = [
        ("Objective Value", "Objective value", True),
        ("Distance per Stop km", "Distance / stop", True),
        ("Cost per Stop GBP", "Cost / stop", True),
        ("Runtime per Stop s", "Runtime / stop", True),
        ("Distance CV %", "Distance stability", True),
        ("Cost CV %", "Cost stability", True),
        ("Convergence Speed Iteration", "Convergence speed", True),
        ("Final Improvement %", "Search improvement", False),
    ]
    available = [(column, label, lower_is_better) for column, label, lower_is_better in metric_specs if column in df and df[column].notna().any()]
    if not available:
        st.info("No additional evaluation metrics are available for this scenario.")
        return

    clean = df.copy()
    algorithms = clean["Algorithm"].tolist()
    labels = [label for _, label, _ in available]
    scores = []
    hover = []
    for _, row in clean.iterrows():
        score_row = []
        hover_row = []
        for column, label, lower_is_better in available:
            series = pd.to_numeric(clean[column], errors="coerce")
            value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            if pd.isna(value):
                score = None
            else:
                min_value = series.min()
                max_value = series.max()
                if pd.isna(min_value) or pd.isna(max_value) or max_value == min_value:
                    score = 100
                elif lower_is_better:
                    score = ((max_value - value) / (max_value - min_value)) * 100
                else:
                    score = ((value - min_value) / (max_value - min_value)) * 100
            score_row.append(None if score is None else round(float(score), 1))
            hover_row.append(f"{row['Algorithm']}<br>{label}: {value:.3f}" if pd.notna(value) else f"{row['Algorithm']}<br>{label}: N/A")
        scores.append(score_row)
        hover.append(hover_row)

    chart_text, grid, bg = chart_theme()
    matrix = pd.DataFrame(scores, index=algorithms, columns=labels).fillna(0)
    cmap = LinearSegmentedColormap.from_list("route_score", ["#F97066", "#FDB022", "#00A862"])
    fig, ax = plt.subplots(figsize=(WIDE_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    image = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=0, ha="center", color=chart_text, fontsize=9)
    ax.set_yticks(range(len(matrix.index)), matrix.index, color=chart_text, fontsize=10)
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix.iloc[row_index, col_index]
            ax.text(col_index, row_index, f"{value:.0f}", ha="center", va="center", color="#101828", fontsize=9, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color(grid)
    ax.tick_params(colors=chart_text)
    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.018)
    cbar.ax.tick_params(colors=chart_text, labelsize=8)
    cbar.outline.set_edgecolor(grid)
    fig.tight_layout(pad=1.3)
    st.pyplot(fig, clear_figure=True)


def performance_charts(df):
    for metric in ["Distance km", "Cost GBP", "Runtime s", "Objective Value"]:
        chart = alt.Chart(df).mark_bar(cornerRadius=5).encode(
            y=alt.Y("Algorithm:N", title=None, sort="-x"),
            x=alt.X(f"{metric}:Q", title=metric),
            color=alt.Color("Algorithm:N", scale=alt.Scale(domain=list(CHART_COLOR_MAP), range=list(CHART_COLOR_MAP.values())), legend=None),
            tooltip=["Algorithm:N", alt.Tooltip(f"{metric}:Q", format=".3f")],
        ).properties(height=MAIN_CHART_HEIGHT_PX)
        st.altair_chart(chart, width="stretch", theme=None)


def convergence_chart(results, chart_key="overview_convergence_chart"):
    rows = []
    for result in results:
        if result.get("Algorithm") == "Brute Force":
            continue
        for point in result.get("history", []):
            for metric in ["Best Distance", "Best Cost", "Best Objective Value"]:
                rows.append({"Algorithm": result["Algorithm"], "Short": result.get("Short", result["Algorithm"]), "Iteration": point["Iteration"], "Metric": metric, "Value": point[metric]})
    if not rows:
        st.info("No convergence history is available for this run.")
        return
    chart_text, grid, bg = chart_theme()
    df = pd.DataFrame(rows)
    metric = "Best Distance"
    plot_df = df[df["Metric"] == metric]
    fig, ax = plt.subplots(figsize=(MAIN_FIG_WIDTH, MAIN_FIG_HEIGHT), facecolor=bg)
    ax.set_facecolor(bg)
    for algorithm, group in plot_df.groupby("Algorithm"):
        group = group.sort_values("Iteration")
        ax.plot(group["Iteration"], group["Value"], label=algorithm, color=CHART_COLOR_MAP.get(algorithm, "#00754A"), linewidth=2.6)
    brute_result = next((result for result in results if result.get("Algorithm") == "Brute Force" and result.get("Distance km") is not None), None)
    if brute_result:
        ax.axhline(brute_result["Distance km"], color="#DC2626", linestyle="--", linewidth=1.8, label="Brute Force exact result")
    ax.set_xlabel("Iteration", color=chart_text, labelpad=10)
    ax.set_ylabel("Best distance / objective", color=chart_text, labelpad=10)
    ax.grid(True, color=grid, linewidth=0.8, alpha=0.65)
    ax.tick_params(colors=chart_text, labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(grid)
    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(chart_text)
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, clear_figure=True)


def render_results_benchmarking(
    scenario_dataset,
    emirate,
    objective,
    route_mode,
    hub,
    stores,
    route_stores,
    best_route,
    results,
    summary_rows,
    comparison_df,
    scored_rows,
    recommended_row,
    winners,
    params,
):
    st.header("Algorithm Benchmarking")
    bio_recommended = best_bio_inspired(scored_rows)
    if scenario_dataset == "Stirling Toy Benchmark":
        st.markdown('<div class="badge-row"><span class="badge">Toy Benchmark - Brute Force Enabled</span><span class="badge">Depot: Stirling Depot</span><span class="badge">Stops: 7</span></div>', unsafe_allow_html=True)
    else:
        bf_available = len(stores) <= BRUTE_FORCE_SAFE_STORE_LIMIT
        badge = "Brute Force Exact Check Available" if bf_available else "Brute Force Disabled for Scale"
        st.markdown(f'<div class="badge-row"><span class="badge">{scenario_dataset}</span><span class="badge">{emirate}</span><span class="badge">{display_hub_name(hub.name)}</span><span class="badge">{badge}</span></div>', unsafe_allow_html=True)

    if recommended_row:
        st.markdown(
            f"""
            <div class="mini-grid">
              <div class="mini-stat"><div class="mini-stat-label">Best Overall</div><div class="mini-stat-value">{recommended_row['Algorithm']}</div></div>
              <div class="mini-stat"><div class="mini-stat-label">Best Bio-inspired</div><div class="mini-stat-value">{bio_recommended['Algorithm'] if bio_recommended else 'N/A'}</div></div>
              <div class="mini-stat"><div class="mini-stat-label">Best Distance</div><div class="mini-stat-value">{winners['Best distance']['Algorithm']}</div></div>
              <div class="mini-stat"><div class="mini-stat-label">Lowest Cost</div><div class="mini-stat-value">{winners['Lowest cost']['Algorithm']}</div></div>
              <div class="mini-stat"><div class="mini-stat-label">Fastest Runtime</div><div class="mini-stat-value">{winners['Fastest runtime']['Algorithm']}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        interpretation(f"The recommendation uses distance, cost, runtime, and stability. {recommended_row['Algorithm']} is the best overall result for this scenario, while {bio_recommended['Algorithm'] if bio_recommended else 'N/A'} is the best bio-inspired method.")

    st.markdown('<div class="evidence-card"><h3>Decision Summary</h3>', unsafe_allow_html=True)
    if recommended_row:
        st.write(f"For {emirate}, the best overall method is {recommended_row['Algorithm']} with {fmt_km(recommended_row.get('Distance km'))}, {fmt_gbp(recommended_row.get('Cost GBP'))}, and {fmt_s(recommended_row.get('Runtime s') or recommended_row.get('Mean Runtime'))}.")
        if bio_recommended:
            st.write(f"For the dissertation's bio-inspired comparison, the strongest bio-inspired method is {bio_recommended['Algorithm']} with {fmt_km(bio_recommended.get('Distance km'))} and {fmt_gbp(bio_recommended.get('Cost GBP'))}.")
        st.write("This is a scenario-specific decision. The winner can change when the dataset, number of stops, objective, hub, trials, or parameter values change.")
    else:
        st.write("Run optimisation to generate the decision story.")
    st.markdown("</div>", unsafe_allow_html=True)

    if comparison_df.empty:
        st.info("Run optimisation to generate benchmarking evidence.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        evidence_metric_chart(comparison_df, "Distance km", "Distance by Algorithm", "evidence_distance")
        interpretation("Shorter distance means lower travel effort and often lower delivery exposure, but it must be considered together with cost and runtime.")
    with c2:
        evidence_metric_chart(comparison_df, "Cost GBP", "Cost by Algorithm", "evidence_cost")
        interpretation("Cost comparison shows which algorithm creates the most economical dispatch plan under the same cost formula.")
    with c3:
        evidence_metric_chart(comparison_df, "Runtime s", "Runtime by Algorithm", "evidence_runtime")
        interpretation("Runtime shows computational practicality. A slightly longer route may still be useful if it is found much faster.")

    c4, c5 = st.columns([1.15, 1])
    with c4:
        convergence_chart([result for result in results if result.get("Status", "").startswith("OK")], chart_key="evidence_convergence")
        interpretation("Convergence evidence shows whether Genetic Algorithm, Ant Colony Optimisation, and Forest-inspired search improve as iterations continue. Brute Force is treated as an exact reference, not as a fake iteration curve.")
    with c5:
        scatter = comparison_df.dropna(subset=["Distance km", "Cost GBP"])
        if scatter.empty:
            st.info("No distance/cost data available.")
        else:
            chart_text, grid, bg = chart_theme()
            fig = px.scatter(scatter, x="Distance km", y="Cost GBP", size="Runtime s", color="Algorithm", hover_name="Algorithm", color_discrete_map=CHART_COLOR_MAP, title="Distance vs Cost Trade-off")
            fig.update_layout(
                height=MAIN_CHART_HEIGHT_PX,
                margin=dict(l=12, r=12, t=42, b=28),
                paper_bgcolor=bg,
                plot_bgcolor=bg,
                font=dict(color=chart_text),
                title_font=dict(color=chart_text),
                hoverlabel=dict(bgcolor="#101828", font_color="#F8FAFC", bordercolor="#00A862"),
                xaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, color=chart_text, tickfont=dict(color=chart_text), title_font=dict(color=chart_text)),
                yaxis=dict(gridcolor=grid, zerolinecolor=grid, linecolor=grid, color=chart_text, tickfont=dict(color=chart_text), title_font=dict(color=chart_text)),
            )
            st.plotly_chart(fig, width="stretch", key="evidence_tradeoff", config={"displayModeBar": False})
        interpretation("The trade-off chart helps justify the recommendation when one algorithm is cheaper but another is faster or shorter.")

    bf_row = next((row for row in summary_rows if row["Algorithm"] == "Brute Force" and row.get("Distance km") is not None), None)
    baseline_original = next((row for row in summary_rows if row["Algorithm"] == "Original Order" and row.get("Distance km") is not None), None)
    baseline_nn = next((row for row in summary_rows if row["Algorithm"] == "Nearest Neighbour" and row.get("Distance km") is not None), None)
    improvement_rows = []
    for row in summary_rows:
        if row.get("Distance km") is None:
            continue
        if bf_row and row["Algorithm"] != "Brute Force":
            gap = ((row["Distance km"] - bf_row["Distance km"]) / max(bf_row["Distance km"], 0.001)) * 100
            improvement_rows.append({"Algorithm": row["Algorithm"], "Short": row["Short"], "Metric": "Gap to Brute Force optimal %", "Value": gap})
        if baseline_original and row["Algorithm"] != "Original Order":
            improvement = ((baseline_original["Distance km"] - row["Distance km"]) / max(baseline_original["Distance km"], 0.001)) * 100
            improvement_rows.append({"Algorithm": row["Algorithm"], "Short": row["Short"], "Metric": "Improvement over Original %", "Value": improvement})
        if baseline_nn and row["Algorithm"] != "Nearest Neighbour":
            improvement = ((baseline_nn["Distance km"] - row["Distance km"]) / max(baseline_nn["Distance km"], 0.001)) * 100
            improvement_rows.append({"Algorithm": row["Algorithm"], "Short": row["Short"], "Metric": "Improvement over NN %", "Value": improvement})

    with st.expander("Additional evaluation evidence", expanded=False):
        st.write("These supporting metrics help justify the comparison without crowding the main view.")
        p1, p2 = st.columns(2)
        with p1:
            if bf_row:
                gap_df = pd.DataFrame([row for row in improvement_rows if row["Metric"] == "Gap to Brute Force optimal %"])
                evidence_metric_chart(gap_df.rename(columns={"Value": "Gap %"}), "Gap %", "Gap to Brute Force Optimal", "evidence_gap", horizontal=True)
                interpretation("A smaller gap means the heuristic algorithm is closer to the exact Brute Force result for the toy/small scenario.")
            else:
                st.info(f"Brute Force exact comparison is available only when the selected scenario has {BRUTE_FORCE_SAFE_STORE_LIMIT} stores or fewer.")
        with p2:
            evidence_metric_chart(comparison_df, "Distance per Stop km", "Distance per Store Stop", "evidence_distance_per_stop", horizontal=True)
            interpretation("Distance per store stop makes emirates with different store counts easier to compare fairly.")

        e1, e2, e3 = st.columns(3)
        with e1:
            evidence_metric_chart(comparison_df, "Cost per Stop GBP", "Cost per Store Stop", "evidence_cost_per_stop", horizontal=True)
        with e2:
            evidence_metric_chart(comparison_df, "Distance CV %", "Distance Variation Across Trials", "evidence_distance_cv", horizontal=True)
        with e3:
            evidence_metric_chart(comparison_df, "Convergence Speed Iteration", "Convergence Speed", "evidence_convergence_speed", horizontal=True)

        q1, q2, q3 = st.columns(3)
        with q1:
            evidence_metric_chart(comparison_df, "Runtime per Stop s", "Runtime per Store Stop", "evidence_runtime_per_stop", horizontal=True)
        with q2:
            evidence_metric_chart(comparison_df, "Cost CV %", "Cost Variation Across Trials", "evidence_cost_cv", horizontal=True)
        with q3:
            evidence_metric_chart(comparison_df, "Final Improvement %", "Search Improvement During Run", "evidence_final_improvement", horizontal=True)

        s1, s2, s3 = st.columns(3)
        with s1:
            if scored_rows:
                score_df = pd.DataFrame([
                    {
                        **row,
                        "Weighted Recommendation Score": row.get("Recommendation Score", 0),
                    }
                    for row in scored_rows
                ])
                evidence_metric_chart(
                    score_df,
                    "Weighted Recommendation Score",
                    "Weighted Recommendation Score",
                    "evidence_recommendation_score",
                    horizontal=True,
                )
        with s2:
            evidence_metric_chart(comparison_df, "Distance Std Dev", "Distance Stability Across Trials", "evidence_stability", horizontal=True)
        with s3:
            win_counts = []
            if winners:
                for label, row in winners.items():
                    win_counts.append({"Algorithm": row["Algorithm"], "Win Type": label, "Count": 1})
            win_df = pd.DataFrame(win_counts).groupby("Algorithm", as_index=False)["Count"].sum() if win_counts else pd.DataFrame()
            evidence_metric_chart(win_df, "Count", "Evidence Win Count", "evidence_wins", horizontal=True)

    with st.expander("Brute Force safety and method notes", expanded=False):
        bf_safety = factorial_rows()
        st.dataframe(bf_safety, width="stretch", hide_index=True, height=220)
        factorial_chart_df = bf_safety.rename(columns={"Possible routes": "Route combinations"})
        factorial_chart_df["Algorithm"] = factorial_chart_df["Stops"].map(lambda stops: f"{stops} stops")
        evidence_metric_chart(factorial_chart_df, "Route combinations", "Factorial Growth of Route Combinations", "evidence_factorial", horizontal=False)
        interpretation(f"Brute Force is useful as an exact check for the Stirling toy benchmark and small emirate scenarios with {BRUTE_FORCE_SAFE_STORE_LIMIT} stores or fewer. It is skipped for larger scenarios because possible routes grow factorially.")

    st.subheader("Evidence Ranking Table")
    ranking = comparison_df.copy()
    if scored_rows:
        score_lookup = {row["Algorithm"]: row.get("Recommendation Score") for row in scored_rows}
        ranking["Weighted Recommendation Score"] = ranking["Algorithm"].map(score_lookup)
    ranking["Distance km"] = ranking["Distance km"].map(lambda value: None if pd.isna(value) else round(value, 2))
    ranking["Cost GBP"] = ranking["Cost GBP"].map(lambda value: None if pd.isna(value) else round(value, 2))
    ranking["Runtime s"] = ranking["Runtime s"].map(lambda value: None if pd.isna(value) else round(value, 3))
    st.dataframe(ranking, width="stretch", hide_index=True, height=260)

    st.subheader("Parameter Justification Snapshot")
    st.dataframe(parameter_justification_table(params), width="stretch", hide_index=True, height=260)
    interpretation("This documents why the adjustable parameters are included. The settings are empirically tuned for the selected dataset and compared through distance, cost, runtime, convergence, and stability.")

    report_text = build_report_text(
        scenario_dataset,
        emirate,
        objective,
        route_mode,
        hub,
        stores,
        summary_rows,
        recommended_row,
        winners,
    )
    st.download_button(
        "Export Evidence Report TXT",
        report_text.encode("utf-8"),
        f"{emirate.lower().replace(' ', '_')}_optimisation_evidence_report.txt",
        "text/plain",
        width="stretch",
    )

    st.markdown('<div class="evidence-card"><h3>Existing Work and Industry Context</h3><p>Commercial routing systems normally combine optimisation, maps, dispatch KPIs, and operational explanations. This academic dashboard does not claim access to Starbucks internal systems. It uses public/prototype data and transparent route optimisation methods for decision-support analysis.</p></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="evidence-card"><h3>Main Research Messages</h3><p>The dashboard demonstrates that algorithm quality should be judged with multiple forms of evidence: distance, cost, runtime, convergence, stability, and baseline improvement. Brute Force is available as an exact check for the Stirling toy benchmark and small emirate scenarios with {BRUTE_FORCE_SAFE_STORE_LIMIT} stores or fewer, while Genetic Algorithm, Ant Colony Optimisation, and Forest-inspired methods remain the main scalable comparison methods.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="evidence-card"><h3>Limitations</h3><p>Results use geographic coordinates and the configured distance matrix/cost formula. Live traffic, delivery windows, driver capacity, road restrictions, and operational constraints are simplified. Therefore, the dashboard should be presented as an academic prototype decision-support tool, not a live production dispatch engine.</p></div>', unsafe_allow_html=True)


if "last_run" not in st.session_state:
    st.session_state.last_run = {
        "algorithm": "Run optimisation",
        "distance": "N/A",
        "cost": "N/A",
        "stops": "N/A",
        "stores": "N/A",
        "avg": "N/A",
    }

def render_sidebar(decision=None):
    with st.sidebar:
        st.markdown('<div class="brand-card"><div class="brand-logo"><span>S</span></div><div><div class="brand-title">Starbucks<br>Route Compass</div><div class="brand-sub">UAE hub-to-store routing</div></div></div>', unsafe_allow_html=True)
        decision = decision or {}
        sidebar_html = '<div class="sidebar-panel"><div class="sidebar-panel-head">Optimisation Result<br><span style="font-weight:500;font-size:12px;">Read-only summary of the latest run</span></div>'
        sidebar_html += (
            '<div class="sidebar-decision">'
            f'<div class="sidebar-decision-title">{decision.get("algorithm", st.session_state.last_run["algorithm"])}</div>'
            f'<div class="sidebar-decision-copy">{decision.get("text", "Run optimisation to generate a recommendation.")}</div>'
            '</div>'
        )
        sidebar_html += '<div class="sidebar-stat-grid">'
        sidebar_html += sidebar_metric("Delivery Area", decision.get("area", "N/A"))
        sidebar_html += sidebar_metric("Assigned Hub", decision.get("hub", "N/A"))
        sidebar_html += sidebar_metric("Objective", decision.get("objective", "N/A"))
        sidebar_html += sidebar_metric("Total Distance", decision.get("distance", st.session_state.last_run["distance"]))
        sidebar_html += sidebar_metric("Estimated Cost", decision.get("cost", st.session_state.last_run["cost"]))
        sidebar_html += sidebar_metric("Runtime", decision.get("runtime", "N/A"))
        sidebar_html += sidebar_metric("Route Stops", decision.get("stops", "N/A"))
        sidebar_html += sidebar_metric("Stores", decision.get("stores", st.session_state.last_run["stores"]))
        sidebar_html += '</div>'
        sidebar_html += "</div>"
        st.markdown(sidebar_html, unsafe_allow_html=True)
        with st.expander("Quick Help"):
            st.write("This dashboard is designed for logistics planners and academic evaluators comparing route optimisation methods on the same delivery scenario.")
            st.write("Choose a dataset, delivery area, and objective, then run optimisation to update routes, costs, rankings, maps, and findings.")
            st.write("The main algorithms are Genetic Algorithm, Ant Colony Optimisation, and Forest-inspired Algorithm. The recommendation score ranks the strongest method for the selected scenario.")

if "theme_icon_choice" not in st.session_state:
    st.session_state.theme_icon_choice = "Sun"

def sync_theme():
    st.session_state.theme_choice = "Dark Mode" if st.session_state.theme_icon_choice == "Moon" else "Light Mode"
    st.session_state["_theme"] = st.session_state.theme_choice

sync_theme()
theme = st.session_state.theme_choice
st.markdown(page_css(theme), unsafe_allow_html=True)
header_left, header_right = st.columns([7.8, 1.1])
with header_left:
    st.markdown(f"""
<div class="app-header">
  <div>
    <div class="app-title">Starbucks Delivery Route Optimisation & Dispatch Dashboard</div>
    <div class="app-subtitle">Find the best delivery route by distance and cost, compare bio-inspired algorithms, and explain the recommended dispatch decision across UAE emirates.</div>
    <div class="header-badge-row">
      <span class="header-badge">Regional hub routing</span>
      <span class="header-badge">Compass-led route evidence</span>
      <span class="header-badge">Starbucks UAE prototype</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
with header_right:
    with st.container(border=True):
        st.markdown('<div class="theme-switch-title">Display</div>', unsafe_allow_html=True)
        theme_default = 1 if st.session_state.get("theme_choice") == "Dark Mode" else 0
        st.radio(
            "Display theme",
            ["Sun", "Moon"],
            format_func=lambda value: "Light" if value == "Sun" else "Dark",
            horizontal=False,
            label_visibility="collapsed",
            key="theme_icon_choice",
            index=theme_default,
            on_change=sync_theme,
        )

with st.container(border=True):
    st.markdown('<div class="setup-title">Route Setup</div><div class="setup-row-note">Choose the dataset, delivery area, and optimisation goal. Run optimisation to refresh rankings, charts, route map, and findings.</div>', unsafe_allow_html=True)
    c0, c1, c2, c_run = st.columns([1.25, 1.15, 1.55, 1.25])
    with c0:
        scenario_dataset = st.selectbox("Dataset", SCENARIOS)
    with c1:
        if scenario_dataset == "Stirling Toy Benchmark":
            st.text_input("Benchmark", "Stirling Toy Map", disabled=True)
            emirate = "Stirling"
        else:
            emirate = st.selectbox("Delivery Area", [name for name in EMIRATE_DATASETS if name != "Abu Dhabi + Dubai"])
    with c2:
        objective = st.selectbox("Optimisation Goal", OBJECTIVES)
    with c_run:
        st.markdown('<div class="run-button-spacer"></div>', unsafe_allow_html=True)
        run_clicked = st.button("Run Route Optimisation", type="primary", width="stretch")
    route_mode = "Single Route"
    run_type = "Single Run"
    hub_strategy = "Auto Regional Hub"
    manual_hub = "Dubai Regional Warehouse"
    trial_count = 1
    selected_algorithms = ["Genetic Algorithm", "Ant Colony Optimisation", "Forest-inspired Algorithm"]
    selected_store_count = len(valid_stores(STIRLING_TOY_DATASET if scenario_dataset == "Stirling Toy Benchmark" else EMIRATE_DATASETS.get(emirate, [])))
    brute_force_available = selected_store_count <= BRUTE_FORCE_SAFE_STORE_LIMIT
    with st.expander("Algorithms to Compare", expanded=False):
        st.caption("Choose the algorithms to evaluate.")
        algorithm_columns = st.columns(4)
        selected_algorithms = []
        if algorithm_columns[0].checkbox("Genetic Algorithm", value=True):
            selected_algorithms.append("Genetic Algorithm")
        if algorithm_columns[1].checkbox("Ant Colony Optimisation", value=True):
            selected_algorithms.append("Ant Colony Optimisation")
        if algorithm_columns[2].checkbox("Forest-inspired Algorithm", value=True):
            selected_algorithms.append("Forest-inspired Algorithm")
        if brute_force_available:
            if algorithm_columns[3].checkbox("Brute Force exact check", value=(scenario_dataset == "Stirling Toy Benchmark")):
                selected_algorithms.append("Brute Force")
            st.caption(f"Brute Force is available as an exact check because this scenario has {selected_store_count} stores, within the {BRUTE_FORCE_SAFE_STORE_LIMIT}-store safety limit.")
        else:
            algorithm_columns[3].checkbox("Brute Force exact check", value=False, disabled=True)
            st.caption(f"Brute Force is skipped because this scenario has {selected_store_count} stores. Exact search is limited to {BRUTE_FORCE_SAFE_STORE_LIMIT} stores or fewer.")
    with st.expander("Route and Trial Options", expanded=False):
        st.caption("Use these when testing dispatch assumptions. Auto hub is recommended for normal UAE routing; manual hub is useful for comparing Abu Dhabi vs Dubai hub service.")
        o1, o2, o3, o4 = st.columns([1.35, 1.6, 1.2, 1.2])
        with o1:
            route_mode = st.selectbox("Route Mode", ROUTE_MODES)
        with o2:
            hub_strategy = st.selectbox("Hub Strategy", ["Auto Regional Hub", "Manual Hub Selection"])
        with o3:
            run_type = st.selectbox("Run Type", ["Single Run", "Multiple Trials"])
        with o4:
            trial_count = st.selectbox("Trials", [1, 5, 10, 20], index=1 if run_type == "Multiple Trials" else 0)
        if hub_strategy == "Manual Hub Selection":
            manual_hub = st.selectbox("Manual Hub", [hub.name for hub in WAREHOUSES], format_func=display_hub_name)

with st.expander("Advanced Parameter Tuning (optional)", expanded=False):
    st.caption("Use this section when you want to test how parameter choices affect route quality, runtime, convergence, and stability. Leave the defaults for a normal dashboard run.")
    g, a, f = st.columns(3)
    with g:
        st.subheader("Genetic Algorithm")
        st.number_input("Genetic Algorithm population size", 5, 300, 30, step=5, key="ga_population")
        st.number_input("Genetic Algorithm generations", 1, 500, 40, step=5, key="ga_generations")
        st.slider("Genetic Algorithm mutation rate", 0.0, 1.0, 0.20, 0.01, key="ga_mutation")
        st.slider("Genetic Algorithm crossover rate", 0.0, 1.0, 0.90, 0.01, key="ga_crossover")
        st.number_input("Genetic Algorithm random seed", 0, 999999, 42, step=1, key="ga_seed")
    with a:
        st.subheader("Ant Colony Optimisation")
        st.number_input("Ant Colony ants", 1, 250, 10, step=1, key="aco_ants")
        st.number_input("Ant Colony iterations", 1, 500, 30, step=5, key="aco_iterations")
        st.slider("Ant Colony alpha", 0.1, 5.0, 1.0, 0.1, key="aco_alpha")
        st.slider("Ant Colony beta", 0.1, 8.0, 3.0, 0.1, key="aco_beta")
        st.slider("Ant Colony evaporation rate", 0.01, 0.95, 0.50, 0.01, key="aco_evaporation")
        st.number_input("Ant Colony pheromone strength", 0.1, 10.0, 1.0, step=0.1, key="aco_pheromone")
        st.number_input("Ant Colony random seed", 0, 999999, 42, step=1, key="aco_seed")
    with f:
        st.subheader("Forest-inspired Algorithm")
        st.number_input("Forest size", 5, 300, 30, step=5, key="forest_size")
        st.number_input("Forest iterations", 1, 500, 40, step=5, key="forest_iterations")
        st.number_input("Forest random seed", 0, 999999, 42, step=1, key="forest_seed")

ga_population = st.session_state.get("ga_population", 30)
ga_generations = st.session_state.get("ga_generations", 40)
ga_mutation = st.session_state.get("ga_mutation", 0.20)
ga_crossover = st.session_state.get("ga_crossover", 0.90)
ga_seed = st.session_state.get("ga_seed", 42)
aco_ants = st.session_state.get("aco_ants", 10)
aco_iterations = st.session_state.get("aco_iterations", 30)
aco_alpha = st.session_state.get("aco_alpha", 1.0)
aco_beta = st.session_state.get("aco_beta", 3.0)
aco_evaporation = st.session_state.get("aco_evaporation", 0.50)
aco_pheromone = st.session_state.get("aco_pheromone", 1.0)
aco_seed = st.session_state.get("aco_seed", 42)
forest_size = st.session_state.get("forest_size", 30)
forest_iterations = st.session_state.get("forest_iterations", 40)
forest_seed = st.session_state.get("forest_seed", 42)

params = {
    "ga_population": int(ga_population),
    "ga_generations": int(ga_generations),
    "ga_mutation": float(ga_mutation),
    "ga_crossover": float(ga_crossover),
    "aco_ants": int(aco_ants),
    "aco_iterations": int(aco_iterations),
    "aco_alpha": float(aco_alpha),
    "aco_beta": float(aco_beta),
    "aco_evaporation": float(aco_evaporation),
    "aco_pheromone": float(aco_pheromone),
    "forest_size": int(forest_size),
    "forest_iterations": int(forest_iterations),
}

if scenario_dataset == "Stirling Toy Benchmark":
    stores = valid_stores(STIRLING_TOY_DATASET)
    hub = STIRLING_DEPOT
    hub_strategy = "Toy Benchmark Depot"
    route_mode = "Single Route"
else:
    stores = valid_stores(EMIRATE_DATASETS.get(emirate, []))
    hub = assigned_hub(emirate, hub_strategy, manual_hub)
route_stores = [hub_stop(hub)] + stores

if not stores:
    st.warning("Actual store data required for this emirate. No optimisation results are available.")
    render_sidebar()
    st.info("Choose another emirate or add validated store coordinates to continue.")
    st.stop()
if not selected_algorithms:
    st.info("Choose at least one algorithm to run the comparison.")

current_run_inputs = {
    "scenario_dataset": scenario_dataset,
    "emirate": emirate,
    "objective": objective,
    "route_mode": route_mode,
    "hub_strategy": hub_strategy,
    "manual_hub": manual_hub,
    "trial_count": int(trial_count),
    "selected_algorithms": tuple(selected_algorithms),
    "params": tuple(sorted(params.items())),
}

should_run_optimisation = run_clicked or "results" not in st.session_state or st.session_state.get("run_inputs") != current_run_inputs
if should_run_optimisation:
    loader_slot = st.empty()
    loader_slot.markdown(route_loader_html(emirate, display_hub_name(hub.name), objective), unsafe_allow_html=True)
    with st.spinner("Optimising selected route scenario..."):
        evaluator = RouteEvaluator(route_stores)
        seed = int(min(ga_seed, aco_seed, forest_seed))
        algorithms_to_run = selected_algorithms[:]
        st.session_state.results = run_trials(algorithms_to_run, evaluator, objective, params, seed, int(trial_count))
        st.session_state.route_stores = route_stores
        st.session_state.hub = hub
        st.session_state.run_inputs = current_run_inputs
    loader_slot.empty()

results = st.session_state.results
route_stores = st.session_state.route_stores
hub = st.session_state.hub
summary_rows, recommended = aggregate(results)
scored_rows, recommended_score_row, winners = recommendation_rows(summary_rows)
if recommended_score_row:
    recommended = recommended_score_row
best_result = recommended.get("_best") if recommended else None
second_result = next_best_row(summary_rows, best_result)
best_route = best_result.get("route", []) if best_result else []
comparison_df = build_comparison_dataframe(summary_rows)
cross_emirate_df = (
    cross_emirate_winner_data(objective, tuple(sorted(params.items())), tuple(selected_algorithms), int(min(ga_seed, aco_seed, forest_seed)))
    if selected_algorithms
    else pd.DataFrame()
)

if best_result:
    avg_distance = best_result["Distance km"] / max(len(stores), 1)
    st.session_state.last_run = {
        "algorithm": best_result["Algorithm"],
        "distance": fmt_km(best_result["Distance km"]),
        "cost": fmt_gbp(best_result["Cost GBP"]),
        "stops": str(len(stores)),
        "stores": str(sum(store.store_count for store in stores)),
        "avg": fmt_km(avg_distance),
    }

bio_result = best_bio_inspired(scored_rows)
total_store_count = sum(store.store_count for store in stores)
recommended_name = best_result.get("Algorithm", "Run optimisation") if best_result else "Run optimisation"
decision_reason = "lowest estimated cost" if objective == "Minimise Cost" else "shortest estimated route"
decision_text = (
    f"{recommended_name} is recommended for {emirate} because it produced the {decision_reason} under the selected objective, hub, and parameter settings."
    if best_result
    else "Run the optimiser to compare the selected algorithms and generate a dispatch recommendation."
)
trial_label = f"{trial_count} trial{'s' if int(trial_count) != 1 else ''}"
render_sidebar({
    "algorithm": recommended_name,
    "text": decision_text,
    "area": emirate,
    "hub": display_hub_name(hub.name),
    "objective": objective,
    "distance": fmt_km(best_result.get("Distance km") if best_result else None),
    "cost": fmt_gbp(best_result.get("Cost GBP") if best_result else None),
    "runtime": fmt_s(best_result.get("Runtime s") if best_result else None),
    "stops": str(len(stores)),
    "stores": str(total_store_count),
})

st.markdown(
    commercial_decision_html(emirate, objective, hub, stores, best_result, second_result, winners, total_store_count),
    unsafe_allow_html=True,
)

tabs = st.tabs(["Algorithm Comparison", "Route Map", "Evidence Table", "Dataset", "Methodology", "Findings"])

with tabs[0]:
    st.markdown(
        '<div class="section-heading"><div class="section-heading-title">Algorithm Comparison</div><div class="section-heading-sub">The main evidence view: ranking, operating metrics, and convergence for the selected scenario.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="badge-row"><span class="badge">{emirate}</span><span class="badge">{display_hub_name(hub.name)}</span><span class="badge">{objective}</span><span class="badge">{trial_label}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="chart-card"><div class="panel-title">Ranked Results</div><div class="panel-caption">Sorted by the active objective value. Lower is better for the selected scenario.</div>', unsafe_allow_html=True)
    ranked_results_chart(comparison_df, objective, "command_ranked_results")
    st.markdown("</div>", unsafe_allow_html=True)

    command_graph_left, command_graph_right = st.columns([1, 1])
    with command_graph_left:
        st.markdown('<div class="chart-card"><div class="panel-title">Metric Breakdown</div><div class="panel-caption">Distance, cost, and runtime shown separately so scales do not clash.</div>', unsafe_allow_html=True)
        metric_strip_chart(comparison_df, "command_metric_breakdown")
        st.markdown("</div>", unsafe_allow_html=True)
    with command_graph_right:
        st.markdown('<div class="chart-card"><div class="panel-title">Search Convergence</div><div class="panel-caption">Shows how each algorithm improves over iterations.</div>', unsafe_allow_html=True)
        convergence_chart([result for result in results if result.get("Status") == "OK"], chart_key="command_convergence")
        st.markdown("</div>", unsafe_allow_html=True)

    evidence_label = "Repeated-trial evidence" if int(trial_count) > 1 else "Detailed ranking table"
    with st.expander(evidence_label, expanded=int(trial_count) > 1):
        if int(trial_count) > 1:
            st.caption(
                f"Summary of {trial_count} seeded runs per algorithm. Mean values show typical performance; "
                "standard deviation (SD) shows repeatability, where lower is more stable."
            )
            trial_summary_rows = build_trial_summary_rows(summary_rows)
            st.dataframe(pd.DataFrame(trial_summary_rows), width="stretch", hide_index=True, height=260)
        else:
            detail_rows = build_algorithm_detail_rows(summary_rows, route_stores)
            st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True, height=260)

        download_left, download_right = st.columns(2)
        with download_left:
            if not comparison_df.empty:
                st.download_button(
                    "Export Statistical Summary CSV",
                    comparison_df.to_csv(index=False).encode("utf-8"),
                    "algorithm_statistical_summary.csv",
                    "text/csv",
                    width="stretch",
                )
        with download_right:
            trial_export_rows = build_trial_export_rows(results, route_stores)
            if trial_export_rows:
                st.download_button(
                    "Export Individual Trial Results CSV",
                    pd.DataFrame(trial_export_rows).to_csv(index=False).encode("utf-8"),
                    "algorithm_trial_results.csv",
                    "text/csv",
                    width="stretch",
                )

    with st.expander("Additional comparison evidence", expanded=False):
        extra_left, extra_right = st.columns([1, 1])
        with extra_left:
            st.markdown('<div class="chart-card"><div class="panel-title">Evaluation Scorecard</div><div class="panel-caption">Normalised 0-100 scores across objective, stability, efficiency, and convergence metrics.</div>', unsafe_allow_html=True)
            evaluation_scorecard_chart(comparison_df, "command_evaluation_scorecard")
            st.markdown("</div>", unsafe_allow_html=True)
        with extra_right:
            st.markdown('<div class="chart-card"><div class="panel-title">Runtime vs Route Quality</div><div class="panel-caption">Shows whether longer computation time produces a better distance or cost result.</div>', unsafe_allow_html=True)
            runtime_quality_chart(comparison_df, objective, "command_runtime_quality")
            st.markdown("</div>", unsafe_allow_html=True)

        extra_left_2, extra_right_2 = st.columns([1, 1])
        with extra_left_2:
            st.markdown('<div class="chart-card"><div class="panel-title">Distance and Cost Per Store</div><div class="panel-caption">Normalises delivery performance by the number of selected Starbucks stops.</div>', unsafe_allow_html=True)
            per_store_efficiency_chart(comparison_df, "command_per_store_efficiency")
            st.markdown("</div>", unsafe_allow_html=True)
        with extra_right_2:
            st.markdown('<div class="chart-card"><div class="panel-title">Stability Across Trials</div><div class="panel-caption">Lower variation means the algorithm is more repeatable when random seeds change.</div>', unsafe_allow_html=True)
            stability_trials_chart(comparison_df, "command_stability_trials")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="panel-title">Winning Algorithm by Emirate</div><div class="panel-caption">Shows the winning algorithm and best route distance for each emirate under the same objective and settings.</div>', unsafe_allow_html=True)
        winner_by_emirate_chart(cross_emirate_df, "command_winner_by_emirate")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="panel-title">Distance vs Cost Trade-off</div><div class="panel-caption">Checks whether shorter routes also reduce estimated delivery cost.</div>', unsafe_allow_html=True)
        distance_cost_static_chart(comparison_df, "command_distance_cost")
        st.markdown("</div>", unsafe_allow_html=True)

with tabs[1]:
    st.markdown(
        '<div class="section-heading"><div class="section-heading-title">Route Operations</div><div class="section-heading-sub">Map, assigned regional hub, and dispatch stop sequence for the selected result.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="route-summary-strip">
          <div class="route-summary-item"><span>Area</span>{emirate}</div>
          <div class="route-summary-item"><span>Hub</span>{display_hub_name(hub.name)}</div>
          <div class="route-summary-item"><span>Algorithm</span>{best_result.get("Algorithm", "N/A") if best_result else "N/A"}</div>
          <div class="route-summary-item"><span>Distance</span>{fmt_km(best_result.get("Distance km") if best_result else None)}</div>
          <div class="route-summary-item"><span>Stops</span>{len(stores)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="chart-card full"><div class="panel-title">Route Sequence Map</div><div class="panel-caption">Shows the recommended hub-to-store order using coordinate-based point-to-point links.</div>', unsafe_allow_html=True)
    if best_route:
        components.html(make_map(route_stores, best_route, hub, emirate)._repr_html_(), height=680, scrolling=False)
        st.markdown('<div class="route-note">Map lines show the optimised stop sequence from the assigned hub, through the selected stores, and back to the hub. Compact routes show store names beside markers; dense routes keep full names available on hover or click.</div>', unsafe_allow_html=True)
    else:
        st.info("Run optimisation to view the route map.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="chart-card full"><div class="panel-title">Dispatch Details</div><div class="panel-caption">Full route sequence for the selected recommended result.</div>', unsafe_allow_html=True)
    if best_route:
        route_df = make_route_table(route_stores, best_route, hub.name)
        st.dataframe(route_df, width="stretch", hide_index=True, height=430)
        st.download_button("Export Route CSV", route_df.to_csv(index=False).encode("utf-8"), f"{emirate.lower().replace(' ', '_')}_route.csv", "text/csv", width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with tabs[2]:
    st.markdown(
        '<div class="section-heading"><div class="section-heading-title">Evidence Table</div><div class="section-heading-sub">Sortable algorithm results and parameter evidence for the selected scenario.</div></div>',
        unsafe_allow_html=True,
    )
    detail_rows = build_algorithm_detail_rows(summary_rows, route_stores)
    st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True, height=330)
    if not comparison_df.empty:
        st.download_button("Export Algorithm Summary CSV", comparison_df.to_csv(index=False).encode("utf-8"), "algorithm_summary.csv", "text/csv")

    with st.expander("Parameter justification", expanded=False):
        parameter_df = parameter_justification_table(params)
        st.dataframe(parameter_df, width="stretch", hide_index=True, height=320)
        st.download_button("Export Parameter Justification CSV", parameter_df.to_csv(index=False).encode("utf-8"), "parameter_justification.csv", "text/csv", width="stretch")

with tabs[3]:
    st.markdown(
        '<div class="section-heading"><div class="section-heading-title">Dataset</div><div class="section-heading-sub">Validated store records used by the current optimisation run.</div></div>',
        unsafe_allow_html=True,
    )
    data_df = stores_to_dataframe(stores)
    areas = ["All"] + sorted(data_df["Area"].dropna().unique().tolist())
    selected_area = st.selectbox("Area filter", areas, key="new_dataset_area_filter")
    filtered = data_df if selected_area == "All" else data_df[data_df["Area"] == selected_area]
    st.dataframe(filtered, width="stretch", hide_index=True, height=460)
    st.download_button("Export Dataset CSV", filtered.to_csv(index=False).encode("utf-8"), f"{emirate.lower().replace(' ', '_')}_stores.csv", "text/csv")
    st.caption(f"{DATASET_SOURCE_NOTE} Last updated: {DATASET_LAST_UPDATED}.")

with tabs[4]:
    st.markdown(
        '<div class="section-heading"><div class="section-heading-title">Methodology</div><div class="section-heading-sub">How the route optimisation study was prepared, tested, and implemented.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="evidence-card">
          <h3>Dashboard Purpose and Audience</h3>
          <p>The dashboard is designed for logistics planners, dispatch analysts, and academic evaluators. It supports route decisions by comparing algorithm performance for the same selected Starbucks delivery scenario and highlighting the method that gives the strongest balance of distance, estimated cost, runtime, convergence, and stability.</p>
        </div>
        <div class="validity-grid">
          <div class="validity-card">
            <div class="validity-label">Step 1</div>
            <div class="validity-title">Dataset preparation</div>
            <div class="validity-copy">Store records are prepared with store name, emirate, area or address, latitude, longitude, and store count. Stores without valid coordinates are excluded from routing so the map and distance calculations stay consistent.</div>
          </div>
          <div class="validity-card">
            <div class="validity-label">Step 2</div>
            <div class="validity-title">Toy benchmark calibration</div>
            <div class="validity-copy">Algorithms are first tested on the small Stirling toy benchmark, where Brute Force can be used as an exact reference. The dashboard also allows Brute Force as an optional exact check for very small emirate scenarios within the safety limit.</div>
          </div>
          <div class="validity-card">
            <div class="validity-label">Step 3</div>
            <div class="validity-title">UAE map implementation</div>
            <div class="validity-copy">The calibrated Genetic Algorithm, Ant Colony Optimisation, and Forest-inspired Algorithm are applied to UAE emirate store datasets using the same distance matrix, regional hub model, objective function, and cost formula.</div>
          </div>
          <div class="validity-card">
            <div class="validity-label">Step 4</div>
            <div class="validity-title">Evidence-based recommendation</div>
            <div class="validity-copy">The recommendation layer reviews the route evidence and selects the strongest algorithm for the current scenario. The choice updates when the user changes area, objective, trials, hub strategy, or parameters.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="scenario-card"><h3>Regional Hub Assignment</h3>', unsafe_allow_html=True)
    st.write("Emirates without a dedicated warehouse are served by a major regional hub. Abu Dhabi, Al Ain, and Al Wathba are served from the Abu Dhabi Regional Warehouse. Dubai, Sharjah, Ajman, Umm Al Quwain, Ras Al Khaimah, and Fujairah are served from the Dubai Regional Warehouse.")
    if best_result:
        hub_reason = "chosen automatically under the regional hub model" if hub_strategy == "Auto Regional Hub" else "chosen manually for comparison"
        st.success(f"{emirate} is served from {hub.name}, {hub_reason}. {best_result['Algorithm']} is recommended for this scenario with {fmt_km(best_result['Distance km'])} and {fmt_gbp(best_result['Cost GBP'])}.")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('<div class="evidence-card"><h3>Evaluation Scope</h3><p>The project compares algorithms under equal conditions: the same selected store dataset, regional hub, distance matrix, objective function, cost formula, route mode, and trial setting. The current implementation focuses on route distance, estimated cost, runtime, convergence history, parameter impact, and repeatability. Real-time traffic, delivery time windows, and driver capacity can be added as future operational constraints.</p></div>', unsafe_allow_html=True)

with tabs[5]:
    st.markdown(
        '<div class="section-heading"><div class="section-heading-title">Findings</div><div class="section-heading-sub">Professor-facing summary of the selected scenario, algorithm evidence, route result, and academic interpretation.</div></div>',
        unsafe_allow_html=True,
    )

    ranked_rows = []
    for rank, row in enumerate(sorted(summary_rows, key=lambda r: r.get("Objective Value") if r.get("Objective Value") is not None else float("inf")), start=1):
        ranked_rows.append({
            "Rank": rank if row.get("Objective Value") is not None else "-",
            "Algorithm": row["Algorithm"],
            "Objective Value": row.get("Objective Value"),
            "Distance km": row.get("Distance km"),
            "Cost GBP": row.get("Cost GBP"),
            "Runtime s": row.get("Runtime s") or row.get("Mean Runtime"),
            "Status": row.get("Status", "OK"),
        })

    st.markdown(
        f"""
        <div class="evidence-card">
          <h3>Executive Finding</h3>
          <p>The selected scenario compares Genetic Algorithm, Ant Colony Optimisation, and Forest-inspired Algorithm using the same store dataset, regional hub, distance matrix, objective, cost formula, and parameter settings. The aim is to find the best delivery route in terms of distance and estimated cost, then explain which algorithm is strongest for that scenario.</p>
        </div>
        <div class="purpose-card">
          <div class="purpose-title">Main Achievements Demonstrated</div>
          <div class="purpose-copy">The dashboard shows the full project pipeline: preparing route-ready datasets, calibrating algorithms on a controlled toy example, implementing the methods on UAE emirate maps, ranking the best algorithm from the evidence, and giving the user interactive controls to test different routing scenarios.</div>
          <div class="purpose-grid">
            <div class="purpose-item">
              <div class="purpose-item-label">Data</div>
              <div class="purpose-item-value">Store records prepared for routing, validation, mapping, and CSV export</div>
            </div>
            <div class="purpose-item">
              <div class="purpose-item-label">Calibration</div>
              <div class="purpose-item-value">Algorithms tested on a toy benchmark before UAE rollout</div>
            </div>
            <div class="purpose-item">
              <div class="purpose-item-label">Implementation</div>
              <div class="purpose-item-value">Bio-inspired algorithms applied to UAE emirate routes and regional hubs</div>
            </div>
            <div class="purpose-item">
              <div class="purpose-item-label">Decision Layer</div>
              <div class="purpose-item-value">The scoring model ranks the best method using distance, cost, runtime, convergence, and stability evidence</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    finding_a, finding_b, finding_c = st.columns([1, 1, 1])
    with finding_a:
        st.markdown('<div class="scenario-card"><h3>1. Main Result</h3>', unsafe_allow_html=True)
        if best_result:
            st.write(f"For {emirate}, the recommended method is {best_result['Algorithm']} with {fmt_km(best_result.get('Distance km'))}, {fmt_gbp(best_result.get('Cost GBP'))}, and {fmt_s(best_result.get('Runtime s'))}.")
            st.write(f"The active optimisation goal is {objective}, so the ranking is based on the selected objective value.")
        else:
            st.write("Run optimisation to generate the main finding.")
        st.markdown("</div>", unsafe_allow_html=True)
    with finding_b:
        st.markdown('<div class="scenario-card"><h3>2. Scenario Context</h3>', unsafe_allow_html=True)
        st.write(f"Dataset: {scenario_dataset}")
        st.write(f"Emirate: {emirate}")
        st.write(f"Assigned hub: {display_hub_name(hub.name)}")
        st.write(f"Trials: {trial_label}")
        st.markdown("</div>", unsafe_allow_html=True)
    with finding_c:
        st.markdown('<div class="scenario-card"><h3>3. Comparison Finding</h3>', unsafe_allow_html=True)
        bio_result = best_bio_inspired(scored_rows)
        if bio_result:
            st.write(f"For the dissertation comparison, the strongest bio-inspired method in this run is {bio_result['Algorithm']}.")
        if winners:
            st.write(f"Best distance: {winners.get('Best distance', {}).get('Algorithm', 'N/A')}. Lowest cost: {winners.get('Lowest cost', {}).get('Algorithm', 'N/A')}. Fastest runtime: {winners.get('Fastest runtime', {}).get('Algorithm', 'N/A')}.")
        st.write("The result is scenario-specific and updates when the emirate, hub strategy, optimisation goal, trial count, or algorithm parameters change.")
        st.markdown("</div>", unsafe_allow_html=True)

    validity_title, validity_copy = scenario_validity_note(len(stores))
    st.markdown(
        f"""
        <div class="section-heading">
          <div class="section-heading-title">Project Validity Check</div>
          <div class="section-heading-sub">Academic interpretation of the selected scenario and the evidence produced by the dashboard.</div>
        </div>
        <div class="validity-grid">
          <div class="validity-card">
            <div class="validity-label">Comparison design</div>
            <div class="validity-title">Fair algorithm evaluation</div>
            <div class="validity-copy">All selected algorithms are run on the same emirate, store list, regional hub, distance matrix, objective function, and cost formula. This makes the comparison fair for the selected scenario.</div>
          </div>
          <div class="validity-card">
            <div class="validity-label">Scenario strength</div>
            <div class="validity-title">{validity_title}</div>
            <div class="validity-copy">{validity_copy}</div>
          </div>
          <div class="validity-card">
            <div class="validity-label">Model scope</div>
            <div class="validity-title">Decision-support model</div>
            <div class="validity-copy">The route evidence is based on validated store coordinates and the configured cost model. The dashboard focuses on route quality, estimated cost, runtime, convergence, and repeatability across trials.</div>
          </div>
          <div class="validity-card">
            <div class="validity-label">Research contribution</div>
            <div class="validity-title">Starbucks UAE route optimisation study</div>
            <div class="validity-copy">The dashboard connects public store-location data, regional hub assignment, bio-inspired optimisation, visual route evidence, and ranked performance metrics into one academic evaluation tool.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading"><div class="section-heading-title">Visual Evidence</div><div class="section-heading-sub">The same comparison evidence from the main dashboard, organised as a readable findings section.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card"><div class="panel-title">Ranked Results</div><div class="panel-caption">Sorted by the active objective value. Lower is better for this scenario.</div>', unsafe_allow_html=True)
    ranked_results_chart(comparison_df, objective, "findings_ranked_results")
    st.markdown("</div>", unsafe_allow_html=True)

    visual_left, visual_right = st.columns([1, 1])
    with visual_left:
        st.markdown('<div class="chart-card"><div class="panel-title">Metric Breakdown</div><div class="panel-caption">Distance, cost, and runtime are separated so the scales do not clash.</div>', unsafe_allow_html=True)
        metric_strip_chart(comparison_df, "findings_metric_breakdown")
        st.markdown("</div>", unsafe_allow_html=True)
    with visual_right:
        st.markdown('<div class="chart-card"><div class="panel-title">Search Convergence</div><div class="panel-caption">Shows how each bio-inspired algorithm improves across iterations.</div>', unsafe_allow_html=True)
        convergence_chart([result for result in results if result.get("Status") == "OK"], chart_key="findings_convergence")
        st.markdown("</div>", unsafe_allow_html=True)

    visual_left_2, visual_right_2 = st.columns([1, 1])
    with visual_left_2:
        st.markdown('<div class="chart-card"><div class="panel-title">Evaluation Scorecard</div><div class="panel-caption">Normalised 0-100 comparison across objective, stability, efficiency, and convergence metrics.</div>', unsafe_allow_html=True)
        evaluation_scorecard_chart(comparison_df, "findings_evaluation_scorecard")
        st.markdown("</div>", unsafe_allow_html=True)
    with visual_right_2:
        st.markdown('<div class="chart-card"><div class="panel-title">Distance vs Cost Trade-off</div><div class="panel-caption">Shows whether shorter routes also reduce estimated cost.</div>', unsafe_allow_html=True)
        distance_cost_static_chart(comparison_df, "findings_distance_cost")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Supporting performance metrics", expanded=False):
        support_left, support_right = st.columns([1, 1])
        with support_left:
            st.markdown('<div class="chart-card"><div class="panel-title">Runtime vs Route Quality</div><div class="panel-caption">Compares computational effort against the selected distance/cost objective.</div>', unsafe_allow_html=True)
            runtime_quality_chart(comparison_df, objective, "findings_runtime_quality")
            st.markdown("</div>", unsafe_allow_html=True)
        with support_right:
            st.markdown('<div class="chart-card"><div class="panel-title">Distance and Cost Per Store</div><div class="panel-caption">Normalised efficiency evidence for scenarios with different store counts.</div>', unsafe_allow_html=True)
            per_store_efficiency_chart(comparison_df, "findings_per_store_efficiency")
            st.markdown("</div>", unsafe_allow_html=True)
        support_left_2, support_right_2 = st.columns([1, 1])
        with support_left_2:
            st.markdown('<div class="chart-card"><div class="panel-title">Stability Across Trials</div><div class="panel-caption">Shows how repeatable the result is when multiple trials are enabled.</div>', unsafe_allow_html=True)
            stability_trials_chart(comparison_df, "findings_stability_trials")
            st.markdown("</div>", unsafe_allow_html=True)
        with support_right_2:
            st.markdown('<div class="chart-card"><div class="panel-title">Winning Algorithm by Emirate</div><div class="panel-caption">Shows the winning algorithm and best route distance for each emirate under the selected objective and settings.</div>', unsafe_allow_html=True)
            winner_by_emirate_chart(cross_emirate_df, "findings_winner_by_emirate")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="chart-card"><div class="panel-title">Ranked Results Table</div><div class="panel-caption">Table version of the ranked chart for reporting and screenshots.</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(ranked_rows), width="stretch", hide_index=True, height=260)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Route evidence", expanded=False):
        if best_route:
            st.write(f"The selected dispatch route starts and ends at {hub.name}.")
            components.html(make_map(route_stores, best_route, hub, emirate)._repr_html_(), height=520, scrolling=False)
            route_df = make_route_table(route_stores, best_route, hub.name)
            st.dataframe(route_df, width="stretch", hide_index=True, height=300)
        else:
            st.info("No route evidence is available yet.")

    st.markdown('<div class="chart-card"><div class="panel-title">Raw Evidence Table</div><div class="panel-caption">The same metrics used to produce the comparison charts in the Algorithm Comparison tab.</div>', unsafe_allow_html=True)
    metric_columns = [
        "Algorithm",
        "Objective Value",
        "Distance km",
        "Cost GBP",
        "Runtime s",
        "Distance per Stop km",
        "Cost per Stop GBP",
        "Runtime per Stop s",
        "Distance CV %",
        "Cost CV %",
        "Distance Spread km",
        "Cost Spread GBP",
        "Convergence Speed Iteration",
        "Final Improvement %",
    ]
    available_columns = [column for column in metric_columns if column in comparison_df.columns]
    if available_columns:
        st.dataframe(comparison_df[available_columns], width="stretch", hide_index=True, height=340)
        st.download_button("Export Findings Evidence CSV", comparison_df[available_columns].to_csv(index=False).encode("utf-8"), "findings_evidence.csv", "text/csv", width="stretch")
    else:
        st.info("No raw evaluation metrics are available yet.")
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Parameter justification evidence", expanded=False):
        parameter_df = parameter_justification_table(params)
        st.write("Parameters are empirically tuned for the selected dataset by comparing their effect on route quality, estimated cost, runtime, convergence, and stability.")
        st.dataframe(parameter_df, width="stretch", hide_index=True, height=320)
        st.download_button("Export Findings Parameter CSV", parameter_df.to_csv(index=False).encode("utf-8"), "findings_parameter_justification.csv", "text/csv", width="stretch")

    with st.expander("Academic interpretation and limitations", expanded=False):
        st.write("All algorithms are compared under the same selected emirate, store dataset, distance matrix, objective function, cost formula, route mode, hub strategy, and trial setting.")
        st.write(f"Brute Force is available only as an exact check for scenarios with {BRUTE_FORCE_SAFE_STORE_LIMIT} stores or fewer. This includes the Stirling toy benchmark and very small emirates, while larger UAE scenarios rely on the scalable bio-inspired algorithms because route combinations grow factorially.")
        st.write("The current prototype focuses on algorithm comparison using geographic coordinates and estimated route connections. Live traffic, delivery windows, driver capacity, and road-network navigation are suitable next-stage extensions.")

st.stop()

render_sidebar()

bio_result = best_bio_inspired(scored_rows)
st.markdown(
    '<div class="section-heading"><div class="section-heading-title">Route Performance Summary</div><div class="section-heading-sub">Main result from the selected scenario and algorithm settings.</div></div>',
    unsafe_allow_html=True,
)
render_kpis([
    ("B", "Selected Emirate", emirate, "UAE delivery area"),
    ("G", "Best Bio-inspired", bio_result.get("Algorithm", "N/A") if bio_result else "N/A", "Main algorithms"),
    ("D", "Total Distance", fmt_km(best_result.get("Distance km") if best_result else None), "Estimated route"),
    ("C", "Estimated Cost", fmt_gbp(best_result.get("Cost GBP") if best_result else None), "Total cost"),
])
with st.expander("More run details", expanded=False):
    render_kpis([
        ("O", "Objective", objective.replace("Minimise ", "Min. "), "Comparison target"),
        ("T", "Best Overall", best_result.get("Algorithm", "N/A") if best_result else "N/A", "Selected algorithms"),
        ("R", "Runtime", fmt_s(best_result.get("Runtime s") if best_result else None), "Computation time"),
        ("S", "Route Stops", str(len(stores)), "Total stops"),
        ("U", "Stores Represented", str(sum(store.store_count for store in stores)), "Unique stores"),
        ("H", "Assigned Hub", display_hub_name(hub.name), hub.name),
        ("M", "Route Mode", route_mode, "Dispatch model"),
        ("N", "Trials", str(trial_count), "Runs per algorithm"),
    ])

tabs = st.tabs(["Benchmarking", "Dispatch Overview", "Route Map", "Algorithm Results", "Parameter Tuning", "Dataset", "Method Notes"])

with tabs[0]:
    render_results_benchmarking(
        scenario_dataset,
        emirate,
        objective,
        route_mode,
        hub,
        stores,
        route_stores,
        best_route,
        results,
        summary_rows,
        comparison_df,
        scored_rows,
        recommended_score_row,
        winners,
        params,
    )

with tabs[1]:
    st.subheader("Route Preview")
    st.caption("A compact operational preview of the best overall result. Use Results & Evidence for the main algorithm comparison.")
    top_left, top_mid, top_right = st.columns([1.05, 1.05, 1.25])
    with top_left:
        st.markdown('<div class="chart-card"><b>1. Algorithm Comparison</b>', unsafe_allow_html=True)
        if comparison_df.empty:
            st.info("Run optimisation to view results.")
        else:
            grouped_chart(comparison_df)
        st.markdown("</div>", unsafe_allow_html=True)
    with top_mid:
        st.markdown('<div class="chart-card"><b>2. Algorithm Convergence Over Iterations</b>', unsafe_allow_html=True)
        convergence_chart([result for result in results if result.get("Status") == "OK"], chart_key="overview_convergence_chart")
        st.markdown("</div>", unsafe_allow_html=True)
    with top_right:
        st.markdown('<div class="chart-card"><b>3. Route Map</b>', unsafe_allow_html=True)
        if best_route:
            components.html(make_map(route_stores, best_route, hub, emirate)._repr_html_(), height=360, scrolling=False)
        else:
            st.info("Run optimisation to view the route map.")
        st.markdown("</div>", unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns([1.55, 1])
    with bottom_left:
        st.markdown('<div class="chart-card"><b>4. Algorithm Results</b>', unsafe_allow_html=True)
        overview_rows = []
        for rank, row in enumerate(sorted(summary_rows, key=lambda r: r.get("Objective Value") if r.get("Objective Value") is not None else float("inf")), start=1):
            avg = (row.get("Distance km") or 0) / max(row.get("Number of Stops") or 1, 1)
            overview_rows.append({
                "Rank": str(rank) if row.get("Objective Value") is not None else "-",
                "Algorithm": row["Algorithm"],
                "Total Distance": fmt_km(row.get("Distance km")),
                "Total Cost": fmt_gbp(row.get("Cost GBP")),
                "Route Stops": row.get("Number of Stops", "-"),
                "Avg. Distance / Stop": fmt_km(avg) if row.get("Distance km") is not None else "N/A",
                "Runtime": fmt_s(row.get("Runtime s") or row.get("Mean Runtime")),
                "Status": row.get("Status", "OK"),
            })
        st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True, height=250)
        st.markdown("</div>", unsafe_allow_html=True)
    with bottom_right:
        if best_result:
            reason = "lowest total cost" if objective == "Minimise Cost" else "shortest total route distance"
            insight = f"{best_result['Algorithm']} is recommended because it produced the {reason} for {emirate}. The route uses {hub.name}, covers {len(stores)} stops, and estimates {fmt_km(best_result['Distance km'])} at {fmt_gbp(best_result['Cost GBP'])}."
        else:
            insight = "Run optimisation to view the recommended algorithm and practical dispatch explanation."
        st.markdown(f'''
        <div class="recommend-card">
          <div class="recommend-badge">✓</div>
          <h3>5. Recommendation Insight</h3>
          <p>{insight}</p>
        </div>
        ''', unsafe_allow_html=True)

with tabs[2]:
    st.header("Route Map")
    st.write(f"Map mode: {route_mode} | Objective: {objective} | Hub: {hub.name} | Total distance: {fmt_km(best_result.get('Distance km') if best_result else None)}")
    if not best_route:
        st.warning("No valid route is available for the selected scenario.")
    else:
        components.html(make_map(route_stores, best_route, hub, emirate)._repr_html_(), height=620, scrolling=False)
        st.caption("Map lines show the optimised stop sequence using coordinate-based point-to-point links. Compact routes show store names beside markers; dense routes keep full names available on hover or click.")
        st.subheader("Route Sequence")
        route_df = make_route_table(route_stores, best_route, hub.name)
        st.dataframe(route_df, width="stretch", hide_index=True, height=360)
        st.download_button("Export Route CSV", route_df.to_csv(index=False).encode("utf-8"), f"{emirate.lower().replace(' ', '_')}_route.csv", "text/csv")

with tabs[3]:
    st.header("Detailed Algorithm Results")
    detail_rows = []
    for row in summary_rows:
        best = row.get("_best")
        preview = "N/A"
        if best and best.get("route"):
            names = [route_stores[idx].name for idx in best["route"][:6] if isinstance(idx, int) and 0 <= idx < len(route_stores)]
            preview = " -> ".join(names) if names else "N/A"
        detail_rows.append({
            "Algorithm": row["Algorithm"],
            "Parameters Used": "Current controls",
            "Objective Value": row.get("Objective Value"),
            "Distance": row.get("Distance km"),
            "Cost": row.get("Cost GBP"),
            "Runtime": row.get("Runtime s") or row.get("Mean Runtime"),
            "Stops": row.get("Number of Stops"),
            "Status": row.get("Status", "OK"),
            "Best Route Preview": preview,
        })
    st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True, height=360)
    if not comparison_df.empty:
        st.download_button("Export Summary CSV", comparison_df.to_csv(index=False).encode("utf-8"), "algorithm_summary.csv", "text/csv")

with tabs[4]:
    st.header("Parameter Tuning & Algorithm Evaluation")
    st.write("Fair comparison uses the same emirate, same selected store dataset, same distance matrix, same objective function, same cost formula, same route mode, and same regional hub setting.")
    st.info("Algorithm parameters are not claimed to be globally optimal. They are empirically tuned by testing different parameter values and comparing their effect on distance, cost, runtime, and solution stability. The selected parameters are considered suitable for the tested Starbucks UAE delivery scenarios because they provide a strong balance between route quality and computational efficiency.")
    st.subheader("Parameter Justification")
    parameter_df = parameter_justification_table(params)
    st.dataframe(parameter_df, width="stretch", hide_index=True, height=320)
    st.download_button(
        "Export Parameter Justification CSV",
        parameter_df.to_csv(index=False).encode("utf-8"),
        "parameter_justification.csv",
        "text/csv",
        width="stretch",
    )
    st.subheader("Trial Evaluation Metrics")
    evaluation_df = pd.DataFrame([{key: value for key, value in row.items() if not key.startswith("_")} for row in summary_rows])
    st.dataframe(evaluation_df, width="stretch", hide_index=True, height=320)
    st.subheader("Parameter Impact Evidence")
    p_left, p_right = st.columns(2)
    with p_left:
        if not comparison_df.empty:
            evidence_metric_chart(comparison_df, "Mean Runtime", "Runtime Impact by Algorithm", "parameter_runtime_impact", horizontal=True)
            interpretation("Runtime indicates the practical cost of the current parameter settings. Larger populations, more ants, and more iterations normally increase computation time.")
    with p_right:
        if not comparison_df.empty:
            evidence_metric_chart(comparison_df, "Distance Std Dev", "Stability Impact by Algorithm", "parameter_stability_impact", horizontal=True)
            interpretation("Lower distance standard deviation means the current settings produce more repeatable results across trials.")
    st.subheader("Algorithm Convergence Over Iterations")
    convergence_chart([result for result in results if result.get("Status") == "OK"], chart_key="parameter_tuning_convergence_chart")
    st.subheader("Scenario Comparison Table")
    scenarios = []
    for obj in OBJECTIVES:
        for mode in ROUTE_MODES:
            scenarios.append({
                "Scenario": f"{emirate} + {obj.lower()} + {mode.lower()}",
                "Algorithm": best_result.get("Algorithm", "N/A") if best_result else "N/A",
                "Best distance": best_result.get("Distance km") if best_result else None,
                "Mean cost": recommended.get("Mean Cost") if recommended else None,
                "Mean runtime": recommended.get("Mean Runtime") if recommended else None,
                "Standard deviation": recommended.get("Distance Std Dev") if recommended else None,
                "Recommended algorithm": best_result.get("Algorithm", "N/A") if best_result else "N/A",
            })
    st.dataframe(pd.DataFrame(scenarios), width="stretch", hide_index=True)

with tabs[5]:
    st.header("Dataset")
    st.write("The table shows the selected emirate's actual Starbucks store locations, areas, coordinates, and store count.")
    data_df = stores_to_dataframe(stores)
    areas = ["All"] + sorted(data_df["Area"].dropna().unique().tolist())
    selected_area = st.selectbox("Area filter", areas)
    filtered = data_df if selected_area == "All" else data_df[data_df["Area"] == selected_area]
    st.dataframe(filtered, width="stretch", hide_index=True, height=420)
    st.download_button("Export Dataset CSV", filtered.to_csv(index=False).encode("utf-8"), f"{emirate.lower().replace(' ', '_')}_stores.csv", "text/csv")
    st.caption(f"{DATASET_SOURCE_NOTE} Last updated: {DATASET_LAST_UPDATED}.")

with tabs[6]:
    st.header("Method Notes")
    st.markdown('<div class="scenario-card"><h3>Regional Hub Assignment</h3>', unsafe_allow_html=True)
    st.write("Emirates without a dedicated warehouse are served by the nearest major regional hub. Abu Dhabi, Al Ain, and Al Wathba are served from the Abu Dhabi Regional Warehouse. Dubai, Sharjah, Ajman, Umm Al Quwain, Ras Al Khaimah, and Fujairah are served from the Dubai Regional Warehouse. This avoids creating artificial warehouses for every emirate and reflects a regional dispatch model.")
    if best_result:
        reason = "lowest total cost" if objective == "Minimise Cost" else "shortest total route distance"
        hub_reason = "chosen automatically under the regional hub model" if hub_strategy == "Auto Regional Hub" else "chosen manually for comparison"
        st.success(f"{emirate} is served from {hub.name}, {hub_reason}. {best_result['Algorithm']} is recommended because it produced the {reason}: {fmt_km(best_result['Distance km'])} and {fmt_gbp(best_result['Cost GBP'])}.")
    else:
        st.info("Run optimisation to view the selected route insight.")
    st.markdown("</div>", unsafe_allow_html=True)
