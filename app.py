import datetime
from email.utils import parsedate_to_datetime
import urllib.parse
from bs4 import BeautifulSoup
from FinMind.data import DataLoader
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import urllib3
import yfinance as yf

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
st.set_page_config(page_title="台股樹精靈 AI 短線與八大產業鏈戰情室", layout="wide")

# ==========================================
# 1. 台股八大核心上中下游產業鏈資料庫
# ==========================================
INDUSTRY_CHAINS = [
    {
        "name": "晶圓代工與先進製程產業鏈", "kw": "半導體 晶圓代工 CoWoS 台灣",
        "up": [{"code": "3583", "role": "濕製程設備"}, {"code": "6187", "role": "CoWoS設備"}, {"code": "6488", "role": "半導體矽晶圓"}, {"code": "1560", "role": "再生晶圓"}],
        "mid": [{"code": "2330", "role": "晶圓代工龍頭"}, {"code": "2303", "role": "成熟製程晶圓"}],
        "down": [{"code": "2454", "role": "手機/AI晶片"}, {"code": "3711", "role": "先進封裝測試"}, {"code": "3034", "role": "驅動IC設計"}, {"code": "2449", "role": "AI晶片測試"}],
    },
    {
        "name": "AI 伺服器與雲端硬體產業鏈", "kw": "AI伺服器 水冷散熱 ODM 台灣",
        "up": [{"code": "3017", "role": "AI散熱模組"}, {"code": "3324", "role": "水冷散熱板"}, {"code": "2383", "role": "高頻高速CCL"}, {"code": "3533", "role": "高速連接器"}],
        "mid": [{"code": "2317", "role": "AI機櫃組裝"}, {"code": "2382", "role": "AI伺服器組裝"}],
        "down": [{"code": "3231", "role": "AI運算整機"}, {"code": "6669", "role": "CSP資料中心"}, {"code": "2356", "role": "企業級伺服器"}, {"code": "2357", "role": "終端AI品牌"}],
    },
    {
        "name": "IC 設計與矽智財 IP 產業鏈", "kw": "IC設計 矽智財 ASIC 台灣",
        "up": [{"code": "3443", "role": "矽智財ASIC"}, {"code": "3035", "role": "矽智財IP"}, {"code": "3661", "role": "客製化AI晶片"}],
        "mid": [{"code": "2454", "role": "IC設計龍頭"}, {"code": "2379", "role": "網通與PC晶片"}],
        "down": [{"code": "3711", "role": "晶片封裝測試"}, {"code": "6239", "role": "記憶體封測"}, {"code": "2344", "role": "記憶體製造"}],
    },
    {
        "name": "重電設備與綠能儲能產業鏈", "kw": "重電 台電強韌電網 綠能儲能",
        "up": [{"code": "1609", "role": "高壓電線電纜"}, {"code": "1605", "role": "電線電纜"}, {"code": "9958", "role": "離岸風電基礎"}],
        "mid": [{"code": "1519", "role": "高壓變壓器"}, {"code": "1513", "role": "重電微電網"}, {"code": "1503", "role": "重電設備"}],
        "down": [{"code": "1504", "role": "工業馬達工程"}, {"code": "6806", "role": "再生能源儲能"}, {"code": "2308", "role": "智慧電網充電"}],
    },
    {
        "name": "海運貨櫃、散裝與航空物流鏈", "kw": "貨櫃航運 運價指數 航空貨運 台灣",
        "up": [{"code": "2208", "role": "造船海事工程"}, {"code": "2636", "role": "海空運承攬"}, {"code": "5608", "role": "陸海聯運倉儲"}],
        "mid": [{"code": "2603", "role": "貨櫃航運龍頭"}, {"code": "2609", "role": "貨櫃航運"}, {"code": "2615", "role": "近洋遠洋貨櫃"}],
        "down": [{"code": "2606", "role": "散裝船運"}, {"code": "2637", "role": "中小型散裝"}, {"code": "2618", "role": "客貨運航空"}, {"code": "2610", "role": "客貨運航空"}],
    },
    {
        "name": "台灣金融控股（壽險 / 銀行 / 證券）", "kw": "金控 獲利 央行利率 台灣金融股",
        "up": [{"code": "2886", "role": "官股外匯企金"}, {"code": "2892", "role": "官股商業銀行"}, {"code": "5880", "role": "官股房貸消金"}],
        "mid": [{"code": "2881", "role": "壽險銀行雙引擎"}, {"code": "2882", "role": "大型壽險金控"}, {"code": "2891", "role": "消金財富管理"}],
        "down": [{"code": "2884", "role": "數位金融消金"}, {"code": "2885", "role": "證券經紀龍頭"}, {"code": "2883", "role": "壽險創投金控"}],
    },
    {
        "name": "生技醫療、新藥研發與 CDMO 產業鏈", "kw": "台灣生技 新藥解盲 CDMO 醫療",
        "up": [{"code": "1789", "role": "原料藥製造"}, {"code": "4746", "role": "原料藥中間體"}, {"code": "4162", "role": "臨床前新藥"}],
        "mid": [{"code": "6446", "role": "新藥FDA認證"}, {"code": "6472", "role": "國際CDMO代工"}, {"code": "1795", "role": "特殊學名藥"}],
        "down": [{"code": "4743", "role": "抗感染新藥"}, {"code": "1760", "role": "腎臟新藥醫材"}, {"code": "4128", "role": "保健食品通路"}],
    },
    {
        "name": "車用電子、電動車與零組件產業鏈", "kw": "電動車 車用電子 充電樁 台灣汽車零組件",
        "up": [{"code": "3665", "role": "車用線束連接"}, {"code": "2355", "role": "車用PCB板"}, {"code": "3552", "role": "車用雷達鏡頭"}],
        "mid": [{"code": "2308", "role": "電動車動力樁"}, {"code": "1536", "role": "電動車齒輪箱"}, {"code": "1319", "role": "車用AM塑膠件"}],
        "down": [{"code": "2201", "role": "電動車品牌"}, {"code": "2207", "role": "汽車代理服務"}, {"code": "2206", "role": "汽機車製造"}],
    },
]

def get_chain(ticker_id, fallback="台股關聯"):
    for c in INDUSTRY_CHAINS:
        if ticker_id in [x["code"] for grp in ("up", "mid", "down") for x in c[grp]]:
            return c
    return {
        "name": f"{fallback} 關聯供應鏈", "kw": f"{fallback} 台灣股市 產業趨勢",
        "up": [{"code": "2330", "role": "半導體指標"}, {"code": "1519", "role": "重電能源指標"}],
        "mid": [{"code": ticker_id, "role": "當前主監控標的"}],
        "down": [{"code": "2317", "role": "電子製造指標"}, {"code": "2881", "role": "金融權值指標"}],
    }

# ==========================================
# 2. 初始化狀態與側邊欄控制台
# ==========================================
defaults = {
    "watchlists": {
        "核心權值與AI": ["2330", "2317", "2454", "2382"],
        "重電與航運": ["1519", "1513", "2603", "2618"],
        "金融與生技車電": ["2881", "2891", "6446", "2308"],
    },
    "active_stock": "2330", "tick_history": {}, "last_vol_map": {}, "alert_logs": []
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.sidebar.title("🌲 樹精靈 AI 戰情控制台")
st.sidebar.subheader("⭐ 自選股清單管理")
sel_grp = st.sidebar.selectbox("選擇自選群組", list(st.session_state["watchlists"].keys()))
cur_wl = st.session_state["watchlists"][sel_grp]

c_add1, c_add2 = st.sidebar.columns([2, 1])
new_code = c_add1.text_input("代號", placeholder="如 1519", label_visibility="collapsed").strip()
if c_add2.button("➕加入") and new_code and new_code not in cur_wl:
    cur_wl.append(new_code)
    st.rerun()

quick_map = {
    "（快速跳轉八大產業指標）": None, "2330 - 晶圓代工": "2330", "2317 - AI伺服器": "2317",
    "2454 - IC設計": "2454", "1519 - 重電綠能": "1519", "2603 - 海運航空": "2603",
    "2881 - 金融控股": "2881", "6446 - 生技新藥": "6446", "2308 - 車用電子": "2308"
}
picked = quick_map[st.sidebar.selectbox("快速跳轉產業鏈", list(quick_map.keys()))]
if picked and st.session_state["active_stock"] != picked:
    st.session_state["active_stock"] = picked
    st.rerun()

wl_cols = st.sidebar.columns(2)
for i, code in enumerate(cur_wl):
    if wl_cols[i % 2].button(f"{'🔴' if code == st.session_state['active_stock'] else '📌'} {code}", key=f"wl_{code}", use_container_width=True):
        st.session_state["active_stock"] = code
        st.rerun()

del_code = st.sidebar.selectbox("移除群組內代號", ["(選擇移除)"] + cur_wl)
if del_code != "(選擇移除)":
    cur_wl.remove(del_code)
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("⏱️ AI 預測與警報設定")
intraday_win = st.sidebar.radio("盤中短線窗口", ["未來 30 分鐘", "未來 60 分鐘"], horizontal=True)
daily_days = st.sidebar.selectbox("波段日線週期(日)", [1, 5, 20], index=1)
auto_refresh = st.sidebar.toggle("盤中每 10 秒自動輪詢", value=True)
prob_th = st.sidebar.slider("AI 漲幅機率警報 (%)", 55, 90, 70, 5)
big_lots = st.sidebar.number_input("外盤大單門檻 (張)", 5, 5000, 50, 10)
toast_on = st.sidebar.checkbox("觸發時彈出快訊通知", value=True)

stock_id = st.session_state["active_stock"]

# ==========================================
# 3. 數據抓取與機器學習共用核心函式
# ==========================================
def fetch_twse_realtime(tickers):
    uniq = list(dict.fromkeys([t.strip() for t in tickers if t.strip()]))
    if not uniq:
        return {}
    ex_ch = "|".join([f"tse_{t}.tw|otc_{t}.tw" for t in uniq])
    url = f"https://twse.com.tw{ex_ch}&json=1&delay=0"
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://twse.com.tw"}
    res_map = {}
    try:
        data = requests.get(url, headers=headers, timeout=5, verify=False).json()
        for info in data.get("msgArray", []):
            c = info.get("c")
            if not c:
                continue
            y = float(info["y"]) if info.get("y") not in ["-", None, ""] else 0.0
            bp = [float(x) for x in info.get("b", "").split("_") if x and x != "-"][:5]
            bv = [int(x) for x in info.get("g", "").split("_") if x and x != "-"][:5]
            ap = [float(x) for x in info.get("a", "").split("_") if x and x != "-"][:5]
            av = [int(x) for x in info.get("f", "").split("_") if x and x != "-"][:5]
            z = info.get("z", "-")
            curr = float(z) if (z != "-" and float(z) > 0) else (bp[0] if bp else y)
            raw_d = info.get("d", "")
            fmt_d = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}" if len(raw_d) == 8 else datetime.date.today().strftime("%Y-%m-%d")
            vol = int(info["v"]) if info.get("v") not in ["-", None, ""] else 0
            res_map[c] = {
                "code": c, "name": info.get("n", c), "date": fmt_d, "time": info.get("t", "--:--:--"),
                "open": float(info["o"]) if info.get("o") not in ["-", None, ""] else curr,
                "high": float(info["h"]) if info.get("h") not in ["-", None, ""] else curr,
                "low": float(info["l"]) if info.get("l") not in ["-", None, ""] else curr,
                "close": curr, "chg": curr - y, "pct": ((curr - y) / y * 100) if y > 0 else 0.0,
                "vol_lots": vol, "vol_shares": vol * 1000,
                "bp": bp, "bv": bv, "ap": ap, "av": av, "bid_sum": sum(bv), "ask_sum": sum(av)
            }
    except Exception:
        pass
    return res_map

def yf_fetch_clean(ticker_id, **kwargs):
    for suffix in (".TW", ".TWO"):
        df = yf.download(f"{ticker_id}{suffix}", progress=False, **kwargs)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            return df.reset_index()
    return None

@st.cache_data(ttl=600)
def get_5m_data(ticker_id):
    return yf_fetch_clean(ticker_id, period="60d", interval="5m")

@st.cache_data(ttl=900)
def get_daily_and_chips(ticker_id):
    end = datetime.date.today() + datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=730)
