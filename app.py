import datetime
from email.utils import parsedate_to_datetime
import re
import urllib.parse
import xml.etree.ElementTree as ET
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
st.markdown('<meta name="google" content="notranslate">', unsafe_allow_html=True)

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
# 3. 零依賴原生 API 數據抓取函式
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

def fetch_finmind_rest(dataset, stock_id_param, start_date=""):
    """直接透過 FinMind 公開 REST API 抓取籌碼與股利，無須安裝 FinMind 套件"""
    url = "https://finmindtrade.com"
    params = {"dataset": dataset, "data_id": stock_id_param}
    if start_date:
        params["start_date"] = start_date
    try:
        r = requests.get(url, params=params, timeout=6).json()
        if r.get("status") == 200 and r.get("data"):
            return pd.DataFrame(r["data"])
    except Exception:
        pass
    return pd.DataFrame()

def yf_fetch_clean(ticker_id, **kwargs):
    for suffix in (".TW", ".TWO"):
try:
df = yf.download(f"{ticker_id}{suffix}", progress=False, **kwargs)
if df is not None and not df.empty:
if isinstance(df.columns, pd.MultiIndex):
df.columns = df.columns.get_level_values(0)
return df.reset_index()
except Exception:
continue
return None
@st.cache_data(ttl=600)
def get_5m_data(ticker_id):
return yf_fetch_clean(ticker_id, period="60d", interval="5m")
@st.cache_data(ttl=900)
def get_daily_and_chips(ticker_id):
end = datetime.date.today() + datetime.timedelta(days=1)
start = end - datetime.timedelta(days=730)
s_str = start.strftime("%Y-%m-%d")
df = yf_fetch_clean(ticker_id, start=start, end=end)
if df is None:
return None
df["Date"] = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d")
inst = fetch_finmind_rest("TaiwanStockInstitutionalInvestorsBuySell", ticker_id, s_str)
if not inst.empty:
inst["net"] = inst["buy"] - inst["sell"]
piv = inst.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0).reset_index()
df = pd.merge(df, piv, left_on="Date", right_on="date", how="left").fillna(0)
mg = fetch_finmind_rest("TaiwanStockMarginPurchaseShortSale", ticker_id, s_str)
if not mg.empty:
mg["Margin_Diff"] = mg["MarginPurchaseTodayBalance"] - mg["MarginPurchaseYesterdayBalance"]
mg["Short_Diff"] = mg["ShortSaleTodayBalance"] - mg["ShortSaleYesterdayBalance"]
df = pd.merge(df, mg[["date", "Margin_Diff", "Short_Diff"]], left_on="Date", right_on="date", how="left").fillna(0)
for col in ["Foreign_Investor", "Investment_Trust", "Margin_Diff", "Short_Diff"]:
if col not in df.columns:
df[col] = 0
return df
def train_predict_rf(df, features, target_col, latest_feat_df, bt_mask):
train_df = df.dropna(subset=features + [target_col]).copy()
if len(train_df) < 60:
return 50.0, {"count": 0, "win_rate": 0, "avg_ret": 0}
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(train_df[features], (train_df[target_col] > 0).astype(int))
prob = round(model.predict_proba(latest_feat_df[features])[0][1] * 100, 1)
bt = train_df[bt_mask.loc[train_df.index]]
stats = {
"count": len(bt),
"win_rate": round((bt[target_col] > 0).mean() * 100, 1) if len(bt) > 0 else 0,
"avg_ret": round(bt[target_col].mean() * 100, 2) if len(bt) > 0 else 0,
}
return prob, stats
def parse_rss_sorted(query_str, limit=10):
"""使用 Python 內建 xml.etree 解析 RSS，無須安裝外部 lxml 套件"""
items, tz_tw = [], datetime.timezone(datetime.timedelta(hours=8))
try:
url = f"google.com{urllib.parse.quote(query_str)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
resp = requests.get(url, timeout=6)
root = ET.fromstring(resp.content)
for it in root.findall(".//item"):
title_el = it.find("title")
link_el = it.find("link")
pub_el = it.find("pubDate")
src_el = it.find("source")
raw_t = pub_el.text if pub_el is not None else ""
try:
dt = parsedate_to_datetime(raw_t).astimezone(tz_tw)
ts, t_fmt = dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")
except Exception:
ts, t_fmt = 0, raw_t
items.append({
"title": title_el.text if title_el is not None else "",
"link": link_el.text if link_el is not None else "",
"source": src_el.text if src_el is not None else "財經媒體",
"time": t_fmt, "ts": ts
})
items.sort(key=lambda x: x["ts"], reverse=True)
except Exception:
pass
return items[:limit]
@st.cache_data(ttl=1200)
def get_info_div_news(ticker_id):
info = {"industry": "電子/傳產", "type": "台股", "name": ticker_id}
df_info = fetch_finmind_rest("TaiwanStockInfo", ticker_id)
if not df_info.empty:
row = df_info.iloc[0]
info = {"industry": row.get("industry_category", "未知"), "type": row.get("type", "台股"), "name": row.get("stock_name", ticker_id)}
df_div = fetch_finmind_rest("TaiwanStockDividend", ticker_id)
if not df_div.empty and "date" in df_div.columns:
df_div = df_div.sort_values(by="date", ascending=False).head(10)
chain = get_chain(ticker_id, info["industry"])
return info, df_div, chain, parse_rss_sorted(f"{ticker_id} {info['name']} 股市"), parse_rss_sorted(chain["kw"])

==========================================
4. 載入資料與渲染樹精靈卡片函式
==========================================
df_daily = get_daily_and_chips(stock_id)
if df_daily is None:
st.error(f"找不到代號 {stock_id} 的資料，請確認輸入正確的台股代號。")
st.stop()
df_5m = get_5m_data(stock_id)
comp_info, df_div, tree_data, stock_news, ind_news = get_info_div_news(stock_id)
tree_codes = [x["code"] for grp in ("up", "mid", "down") for x in tree_data[grp]]
all_codes = list(dict.fromkeys([stock_id] + cur_wl + tree_codes))
def render_card(item, q, prefix):
c, role, is_cur = item["code"], item["role"], (item["code"] == stock_id)
if q:
clr = "#FF4B4B" if q["chg"] > 0 else ("#00C853" if q["chg"] < 0 else "#AAA")
bg = "rgba(255,75,75,0.1)" if q["chg"] > 0 else ("rgba(0,200,83,0.1)" if q["chg"] < 0 else "rgba(128,128,128,0.08)")
st.markdown(f"""

{'🎯 [分析中] ' if is_cur else ''}{role}
{q['name']} ({c}){q['close']:.2f}
{q['chg']:+.2f} ({q['pct']:+.2f}%)
""", unsafe_allow_html=True)
else:
st.markdown(f"{role}
代號 {c}", unsafe_allow_html=True)
if not is_cur and st.button(f"切換分析 {c}", key=f"{prefix}_{c}", use_container_width=True):
st.session_state["active_stock"] = c
st.rerun()

==========================================
5. 盤中每 10 秒自動輪詢戰情室區塊
==========================================
@st.fragment(run_every=(10 if auto_refresh else None))
def live_cockpit():
quotes = fetch_twse_realtime(all_codes)
rt = quotes.get(stock_id)
ticks = st.session_state["tick_history"].setdefault(stock_id, [])
outer_burst = 0
if rt and rt["vol_lots"] > 0:
prev_v = st.session_state["last_vol_map"].get(stock_id)
if prev_v is None:
ticks.insert(0, {"時間": rt["time"], "成交價": f"{rt['close']:.2f}", "單量(張)": 0, "raw": 0, "side": "基準", "盤別": "基準點", "總量(張)": f"{rt['vol_lots']:,}"})
elif rt["vol_lots"] > prev_v:
diff = rt["vol_lots"] - prev_v
a1 = rt["ap"][0] if rt["ap"] else rt["close"]
b1 = rt["bp"][0] if rt["bp"] else rt["close"]
side, lbl = ("外盤", "🔴 外盤(買)") if rt["close"] >= a1 else (("內盤", "🟢 內盤(賣)") if rt["close"] <= b1 else ("中性", "⚪ 中性"))
if side == "外盤":
outer_burst = diff
ticks.insert(0, {"時間": rt["time"], "成交價": f"{rt['close']:.2f}", "單量(張)": diff, "raw": diff, "side": side, "盤別": lbl, "總量(張)": f"{rt['vol_lots']:,}"})
st.session_state["tick_history"][stock_id] = ticks[:30]
st.session_state["last_vol_map"][stock_id] = rt["vol_lots"]
# A. 盤中 30~60 分鐘短線分時模型預測
intra_prob, intra_bt, outer_ratio, vwap_bias = 50.0, {"count": 0, "win_rate": 0, "avg_ret": 0}, 0.5, 0.0
if df_5m is not None and len(df_5m) >= 100:
d5 = df_5m.copy()
bars = 6 if "30" in intraday_win else 12
d5["Ret_5m"], d5["Ret_15m"] = d5["Close"].pct_change(), d5["Close"].pct_change(3)
d5["Vol_Spike"] = d5["Volume"] / (d5["Volume"].rolling(12).mean() + 1)
d5["VWAP"] = (d5["Close"] * d5["Volume"]).rolling(24).sum() / (d5["Volume"].rolling(24).sum() + 1)
d5["VWAP_Bias"] = (d5["Close"] - d5["VWAP"]) / (d5["VWAP"] + 1e-6)
d5["Strength"] = (d5["Close"] - d5["Open"]) / (d5["High"] - d5["Low"] + 1e-6)
d5["Fut_Ret"] = d5["Close"].shift(-bars) / d5["Close"] - 1
f5 = ["Ret_5m", "Ret_15m", "Vol_Spike", "VWAP_Bias", "Strength"]
lat5 = d5[f5].iloc[[-1]].copy()
if rt and rt["close"] > 0:
o_lots = sum(t["raw"] for t in ticks if t["side"] == "外盤")
i_lots = sum(t["raw"] for t in ticks if t["side"] == "內盤")
if (o_lots + i_lots) > 0:
outer_ratio = o_lots / (o_lots + i_lots)
vwap_bias = (rt["close"] - d5["VWAP"].iloc[-1]) / (d5["VWAP"].iloc[-1] + 1e-6)
lat5["VWAP_Bias"], lat5["Strength"] = vwap_bias, np.clip((outer_ratio - 0.5) * 2, -1, 1)
raw_p, intra_bt = train_predict_rf(d5, f5, "Fut_Ret", lat5, (d5["Vol_Spike"] > 1.5) & (d5["VWAP_Bias"] > 0))
intra_prob = round(np.clip(raw_p + (outer_ratio - 0.5) * 16, 5.0, 95.0), 1)
# B. 波段日線籌碼模型預測
dd = df_daily.copy()
if rt:
if rt["date"] in dd["Date"].values:
idx = dd.index[dd["Date"] == rt["date"]][-1]
dd.loc[idx, ["Open", "High", "Low", "Close"]] = [rt["open"], rt["high"], rt["low"], rt["close"]]
if rt["vol_shares"] > 0:
dd.loc[idx, "Volume"] = rt["vol_shares"]
else:
nr = {col: 0 for col in dd.columns}
nr.update({"Date": rt["date"], "Open": rt["open"], "High": rt["high"], "Low": rt["low"], "Close": rt["close"], "Volume": rt["vol_shares"],
"Foreign_Investor": dd["Foreign_Investor"].iloc[-1], "Investment_Trust": dd["Investment_Trust"].iloc[-1],
"Margin_Diff": dd["Margin_Diff"].iloc[-1], "Short_Diff": dd["Short_Diff"].iloc[-1]})
dd = pd.concat([dd, pd.DataFrame([nr])], ignore_index=True)
dd["MA5"], dd["MA20"] = dd["Close"].rolling(5).mean(), dd["Close"].rolling(20).mean()
dd["Vol_Ratio"] = dd["Volume"] / (dd["Volume"].rolling(5).mean() + 1)
dd["Ret_1D"] = dd["Close"].pct_change()
dd["Bias_5"], dd["Bias_20"] = (dd["Close"] - dd["MA5"]) / dd["MA5"], (dd["Close"] - dd["MA20"]) / dd["MA20"]
for c_src, c_dst in [("Foreign_Investor", "F_5D"), ("Investment_Trust", "T_5D"), ("Margin_Diff", "M_5D"), ("Short_Diff", "S_5D")]:
dd[c_dst] = dd[c_src].rolling(5).sum()
dd["Fut_Ret"] = dd["Close"].shift(-daily_days) / dd["Close"] - 1
fd = ["Ret_1D", "Vol_Ratio", "Bias_5", "Bias_20", "F_5D", "T_5D", "M_5D", "S_5D"]
daily_prob, daily_bt = train_predict_rf(dd, fd, "Fut_Ret", dd.iloc[[-1]], (dd["Close"] > dd["MA20"]) & ((dd["T_5D"] > 0) | (dd["F_5D"] > 0)))
lat_d = dd.iloc[-1]
# C. 盤中條件警報觸發判定
now_t = rt["time"] if rt else datetime.datetime.now().strftime("%H:%M:%S")
alerts = []
if intra_prob >= prob_th or daily_prob >= prob_th:
alerts.append(f"🔥 AI 機率警報：{comp_info['name']}({stock_id}) {intraday_win}上漲機率 {intra_prob}%（波段 {daily_prob}%），突破 {prob_th}% 門檻！")
if outer_burst >= big_lots:
alerts.append(f"⚡ 外盤大單警報：{comp_info['name']}({stock_id}) 湧入 {outer_burst:,} 張 外盤買單（成交價 {rt['close']:.2f}），突破 {big_lots} 張門檻！")
for msg in alerts:
st.error(msg)
entry = f"[{now_t}] {msg}"
if not st.session_state["alert_logs"] or st.session_state["alert_logs"][0] != entry:
st.session_state["alert_logs"].insert(0, entry)
st.session_state["alert_logs"] = st.session_state["alert_logs"][:20]
if toast_on:
st.toast(msg, icon="🚨")
# D. 頂部指標看板
curr_p = rt["close"] if rt else lat_d["Close"]
chg = rt["chg"] if rt else (curr_p - dd["Close"].iloc[-2])
pct = rt["pct"] if rt else (chg / dd["Close"].iloc[-2] * 100)
v_lots = rt["vol_lots"] if rt else int(lat_d["Volume"] / 1000)
st.markdown(f"### 📌 {comp_info['name']} ({stock_id}) ｜ {tree_data['name']} ｜ 時間：{now_t}")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("證交所即時價", f"{curr_p:.2f}", f"{chg:+.2f} ({pct:+.2f}%)")
k2.metric("當日累積量", f"{v_lots:,} 張")
k3.metric(f"⚡ {intraday_win}上漲機率", f"{intra_prob}%", f"分時回測勝率 {intra_bt['win_rate']}%")
k4.metric(f"📈 未來 {daily_days} 日波段機率", f"{daily_prob}%", f"日線回測勝率 {daily_bt['win_rate']}%")
k5.metric("外資 / 投信近5日", f"{int(lat_d['F_5D']/1000):+,} / {int(lat_d['T_5D']/1000):+,}張", f"融資5日 {int(lat_d['M_5D']):+,}張")
st.info(f"🤖 盤中短線 AI 判讀：近期明細外盤主動買盤佔比 {outer_ratio*100:.0f}%，分時均價乖離 {vwap_bias*100:+.2f}%。歷史同型態分時放量 {intra_bt['count']} 次，平均短線報酬 {intra_bt['avg_ret']:+.2f}%。")
# E. 五檔報價 | 即時成交明細 | 日K線圖
cb, ct, cc = st.columns([1.15, 1.25, 2.2])
with cb:
st.markdown("#### 📋 最佳五檔委買賣")
if rt and (rt["bp"] or rt["ap"]):
bp, bv, ap, av = rt["bp"] + [None]*5, rt["bv"] + [None]*5, rt["ap"] + [None]*5, rt["av"] + [None]*5
st.dataframe(pd.DataFrame([{"買量": bv[i] or "-", "委買": f"{bp[i]:.2f}" if bp[i] else "-", "委賣": f"{ap[i]:.2f}" if ap[i] else "-", "賣量": av[i] or "-"} for i in range(5)]), hide_index=True, use_container_width=True)
st.caption(f"委買總量：{rt['bid_sum']:,} 張 ｜ 委賣總量：{rt['ask_sum']:,} 張")
else:
st.info("非交易時段或暫無五檔揭示")
with ct:
st.markdown("#### ⏱️ 即時成交明細")
if ticks:
st.dataframe(pd.DataFrame(ticks)[["時間", "成交價", "單量(張)", "盤別", "總量(張)"]], hide_index=True, use_container_width=True, height=225)
else:
st.info("等待盤中撮合更新...")
with cc:
st.markdown("#### 📊 日 K 線與均線")
pdf = dd.tail(80)
fig = go.Figure([
go.Candlestick(x=pdf["Date"], open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], name="K線", increasing_line_color="red", decreasing_line_color="green"),
go.Scatter(x=pdf["Date"], y=pdf["MA5"], line=dict(color="orange", width=1), name="5MA"),
go.Scatter(x=pdf["Date"], y=pdf["MA20"], line=dict(color="blue", width=1.5), name="20MA")
])
fig.update_layout(xaxis_rangeslider_visible=False, height=265, margin=dict(t=5, b=5, l=5, r=5))
st.plotly_chart(fig, use_container_width=True)
st.divider()
# F. 國泰樹精靈風格上下游供應鏈
st.markdown(f"### 🌲 產業供應鏈上下游即時地圖：{tree_data['name']}")
cu, cm, cd = st.columns(3)
with cu:
st.markdown("#### ⬅️ 上游供應商")
for it in tree_data["up"]:
render_card(it, quotes.get(it["code"]), "up")
with cm:
st.markdown("#### 🎯 中游核心製造")
for it in tree_data["mid"]:
render_card(it, quotes.get(it["code"]), "mid")
with cd:
st.markdown("#### ➡️ 下游應用通路")
for it in tree_data["down"]:
render_card(it, quotes.get(it["code"]), "down")
st.divider()
# G. 自選股即時總覽 + 盤中警報紀錄
c_wl, c_al = st.columns([1.4, 1.1])
with c_wl:
st.markdown(f"#### ⭐ {sel_grp} — 即時行情掃描")
rows = [{"代號": w, "名稱": quotes[w]["name"], "成交價": f"{quotes[w]['close']:.2f}", "漲跌": f"{quotes[w]['chg']:+.2f}", "漲跌幅": f"{quotes[w]['pct']:+.2f}%", "總量(張)": f"{quotes[w]['vol_lots']:,}", "時間": quotes[w]["time"]} for w in cur_wl if w in quotes]
if rows:
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
with c_al:
st.markdown("#### 🚨 盤中條件警報觸發紀錄")
if st.session_state["alert_logs"]:
for lg in st.session_state["alert_logs"]:
st.markdown(f"- {lg}")
else:
st.caption(f"監控中：漲幅機率 ≥ {prob_th}% 或單次外盤大單 ≥ {big_lots} 張")
live_cockpit()
st.divider()

==========================================
6. 下半部低頻資料分頁：雙軌即時新聞 | 籌碼圖表 | 公司簡介與股利
==========================================
t_news, t_chips, t_fund = st.tabs(["📰 個股與產業鏈即時新聞（依時間排序）", "🏦 三大法人與融資融券明細", "🏢 個股簡介與歷年股利"])
with t_news:
cn1, cn2 = st.columns(2)
with cn1:
st.markdown(f"#### 📌 個股即時新聞：{comp_info['name']} ({stock_id})")
for n in stock_news:
st.markdown(f"🕒 {n['time']} ｜ {n['source']}
<a href='{n['link']}' target='_blank' style='text-decoration:none; font-weight:600;'>{n['title']}", unsafe_allow_html=True)
with cn2:
st.markdown(f"#### 🏭 產業鏈動態新聞：{tree_data['name']}")
for n in ind_news:
st.markdown(f"🕒 {n['time']} ｜ {n['source']}
<a href='{n['link']}' target='_blank' style='text-decoration:none; font-weight:600;'>{n['title']}", unsafe_allow_html=True)
with t_chips:
rc = df_daily.tail(30)
cc1, cc2 = st.columns(2)
with cc1:
fig1 = go.Figure([go.Bar(x=rc["Date"], y=rc["Foreign_Investor"]/1000, name="外資(張)"), go.Bar(x=rc["Date"], y=rc["Investment_Trust"]/1000, name="投信(張)")])
fig1.update_layout(title="近30日外資與投信買賣超(張)", barmode="group", height=300, margin=dict(t=30, b=10))
st.plotly_chart(fig1, use_container_width=True)
with cc2:
fig2 = go.Figure([go.Bar(x=rc["Date"], y=rc["Margin_Diff"], name="融資增減(張)"), go.Bar(x=rc["Date"], y=rc["Short_Diff"], name="融券增減(張)")])
fig2.update_layout(title="近30日融資與融券增減(張)", barmode="group", height=300, margin=dict(t=30, b=10))
st.plotly_chart(fig2, use_container_width=True)
with t_fund:
st.markdown(f"### 🏢 {comp_info['name']} ({stock_id}) 基本資料簡介")
st.write(f"- 掛牌市場別：{comp_info['type']} ｜ 所屬產業：{comp_info['industry']} ｜ 供應鏈地圖：{tree_data['name']}")
st.markdown("### 💰 歷年股利分派紀錄（近 10 次）")
if not df_div.empty:
cols = [c for c in ["date", "year", "CashEarningsDistribution", "StockEarningsDistribution", "CashExDividendTradingDate"] if c in df_div.columns]
st.dataframe(df_div[cols].rename(columns={"date": "公告日", "year": "年度", "CashEarningsDistribution": "現金股利(元)", "StockEarningsDistribution": "股票股利(元)", "CashExDividendTradingDate": "除息日"}), hide_index=True, use_container_width=True)
