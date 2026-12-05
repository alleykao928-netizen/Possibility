import datetime
from email.utils import parsedate_to_datetime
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

TZ_TW = datetime.timezone(datetime.timedelta(hours=8))

def now_tw():
    return datetime.datetime.now(TZ_TW)

def safe_int(val):
    try:
        return int(float(str(val).replace(",", "").strip()))
    except Exception:
        return 0

def safe_float(val):
    try:
        return float(str(val).replace(",", "").strip())
    except Exception:
        return 0.0

@st.cache_data(ttl=86400)
def get_all_tw_stocks_info():
    info_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r_tse = requests.get("https://twse.com.tw", headers=headers, timeout=8, verify=False).json()
        for row in r_tse:
            c = str(row.get("公司代號", "")).strip()
            if c:
                info_map[c] = {
                    "code": c, "name": str(row.get("公司簡稱", c)).strip(), "full_name": str(row.get("公司名稱", "")).strip(),
                    "market": "台灣證券交易所 (上市)", "industry": str(row.get("產業別", "上市企業")).strip(),
                    "chairman": str(row.get("董事長", "-")).strip(), "ceo": str(row.get("總經理", "-")).strip(),
                    "capital": str(row.get("實收資本額", "-")).strip(), "address": str(row.get("住址", "-")).strip(),
                    "website": str(row.get("網址", "-")).strip(), "biz": str(row.get("主要經營業務", "詳見公開資訊觀測站")).strip(),
                }
    except Exception:
        pass
    try:
        r_otc = requests.get("https://tpex.org.tw", headers=headers, timeout=8, verify=False).json()
        for row in r_otc:
            c = str(row.get("SecuritiesCompanyCode", "")).strip()
            if c and c not in info_map:
                info_map[c] = {
                    "code": c, "name": str(row.get("CompanyAbbreviation", c)).strip(), "full_name": str(row.get("CompanyName", "")).strip(),
                    "market": "證券櫃檯買賣中心 (上櫃)", "industry": str(row.get("SecuritiesIndustryCode", "上櫃企業")).strip(),
                    "chairman": str(row.get("Chairman", "-")).strip(), "ceo": str(row.get("GeneralManager", "-")).strip(),
                    "capital": str(row.get("PaidinCapitalNTDollars", "-")).strip(), "address": str(row.get("Address", "-")).strip(),
                    "website": str(row.get("WebAddress", "-")).strip(), "biz": str(row.get("MainBusiness", "詳見公開資訊觀測站")).strip(),
                }
    except Exception:
        pass
    return info_map

ALL_STOCK_META = get_all_tw_stocks_info()

def get_stock_name(code):
    if code in ALL_STOCK_META and ALL_STOCK_META[code]["name"]:
        return ALL_STOCK_META[code]["name"]
    fb = {"2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2382": "廣達", "1303": "南亞", "2603": "長榮", "1519": "華城", "2881": "富邦金", "6446": "藥華藥", "2308": "台達電", "0050": "元大台灣50"}
    return fb.get(code, code)

INDUSTRY_CHAINS = [
    {"name": "晶圓代工與先進製程產業鏈", "kw": "半導體 晶圓代工 CoWoS 台灣", "up": [{"code": "3583", "role": "濕製程設備"}, {"code": "6187", "role": "CoWoS設備"}, {"code": "6488", "role": "半導體矽晶圓"}, {"code": "1560", "role": "再生晶圓"}], "mid": [{"code": "2330", "role": "晶圓代工龍頭"}, {"code": "2303", "role": "成熟製程晶圓"}], "down": [{"code": "2454", "role": "手機/AI晶片"}, {"code": "3711", "role": "先進封裝測試"}, {"code": "3034", "role": "驅動IC設計"}, {"code": "2449", "role": "AI晶片測試"}]},
    {"name": "AI 伺服器與雲端硬體產業鏈", "kw": "AI伺服器 水冷散熱 ODM 台灣", "up": [{"code": "3017", "role": "AI散熱模組"}, {"code": "3324", "role": "水冷散熱板"}, {"code": "2383", "role": "高頻高速CCL"}, {"code": "3533", "role": "高速連接器"}], "mid": [{"code": "2317", "role": "AI機櫃組裝"}, {"code": "2382", "role": "AI伺服器組裝"}], "down": [{"code": "3231", "role": "AI運算整機"}, {"code": "6669", "role": "CSP資料中心"}, {"code": "2356", "role": "企業級伺服器"}, {"code": "2357", "role": "終端AI品牌"}]},
    {"name": "IC 設計與矽智財 IP 產業鏈", "kw": "IC設計 矽智財 ASIC 台灣", "up": [{"code": "3443", "role": "矽智財ASIC"}, {"code": "3035", "role": "矽智財IP"}, {"code": "3661", "role": "客製化AI晶片"}], "mid": [{"code": "2454", "role": "IC設計龍頭"}, {"code": "2379", "role": "網通與PC晶片"}], "down": [{"code": "3711", "role": "晶片封裝測試"}, {"code": "6239", "role": "記憶體封測"}, {"code": "2344", "role": "記憶體製造"}]},
    {"name": "重電設備與綠能儲能產業鏈", "kw": "重電 台電強韌電網 綠能儲能", "up": [{"code": "1609", "role": "高壓電線電纜"}, {"code": "1605", "role": "電線電纜"}, {"code": "9958", "role": "離岸風電基礎"}], "mid": [{"code": "1519", "role": "高壓變壓器"}, {"code": "1513", "role": "重電微電網"}, {"code": "1503", "role": "重電設備"}], "down": [{"code": "1504", "role": "工業馬達工程"}, {"code": "6806", "role": "再生能源儲能"}, {"code": "2308", "role": "智慧電網充電"}]},
    {"name": "海運貨櫃、散裝與航空物流鏈", "kw": "貨櫃航運 運價指數 航空貨運 台灣", "up": [{"code": "2208", "role": "造船海事工程"}, {"code": "2636", "role": "海空運承攬"}, {"code": "5608", "role": "陸海聯運倉儲"}], "mid": [{"code": "2603", "role": "貨櫃航運龍頭"}, {"code": "2609", "role": "貨櫃航運"}, {"code": "2615", "role": "近洋遠洋貨櫃"}], "down": [{"code": "2606", "role": "散裝船運"}, {"code": "2637", "role": "中小型散裝"}, {"code": "2618", "role": "客貨運航空"}, {"code": "2610", "role": "客貨運航空"}]},
    {"name": "台灣金融控股（壽險 / 銀行 / 證券）", "kw": "金控 獲利 央行利率 台灣金融股", "up": [{"code": "2886", "role": "官股外匯企金"}, {"code": "2892", "role": "官股商業銀行"}, {"code": "5880", "role": "官股房貸消金"}], "mid": [{"code": "2881", "role": "壽險銀行雙引擎"}, {"code": "2882", "role": "大型壽險金控"}, {"code": "2891", "role": "消金財富管理"}], "down": [{"code": "2884", "role": "數位金融消金"}, {"code": "2885", "role": "證券經紀龍頭"}, {"code": "2883", "role": "壽險創投金控"}]},
    {"name": "生技醫療、新藥研發與 CDMO 產業鏈", "kw": "台灣生技 新藥解盲 CDMO 醫療", "up": [{"code": "1789", "role": "原料藥製造"}, {"code": "4746", "role": "原料藥中間體"}, {"code": "4162", "role": "臨床前新藥"}], "mid": [{"code": "6446", "role": "新藥FDA認證"}, {"code": "6472", "role": "國際CDMO代工"}, {"code": "1795", "role": "特殊學名藥"}], "down": [{"code": "4743", "role": "抗感染新藥"}, {"code": "1760", "role": "腎臟新藥醫材"}, {"code": "4128", "role": "保健食品通路"}]},
    {"name": "車用電子、電動車與零組件產業鏈", "kw": "電動車 車用電子 充電樁 台灣汽車零組件", "up": [{"code": "3665", "role": "車用線束連接"}, {"code": "2355", "role": "車用PCB板"}, {"code": "3552", "role": "車用雷達鏡頭"}], "mid": [{"code": "2308", "role": "電動車動力樁"}, {"code": "1536", "role": "電動車齒輪箱"}, {"code": "1319", "role": "車用AM塑膠件"}], "down": [{"code": "2201", "role": "電動車品牌"}, {"code": "2207", "role": "汽車代理服務"}, {"code": "2206", "role": "汽機車製造"}]},
    {"name": "塑膠石化、電子材料與紡織產業鏈", "kw": "台塑四寶 銅箔基板 玻纖布 石化", "up": [{"code": "1301", "role": "石化上游原料"}, {"code": "6505", "role": "煉油與烯烴上游"}], "mid": [{"code": "1303", "role": "電子材料與塑膠"}, {"code": "1326", "role": "化纖與芳香烴"}], "down": [{"code": "2383", "role": "銅箔基板應用"}, {"code": "1402", "role": "聚酯纖維與紡織"}]},
]

def get_chain(ticker_id, fallback="台股關聯"):
    for c in INDUSTRY_CHAINS:
        if ticker_id in [x["code"] for grp in ("up", "mid", "down") for x in c[grp]]:
            return c
    return {"name": f"{fallback} 關聯供應鏈", "kw": f"{fallback} 台灣股市 產業趨勢", "up": [{"code": "2330", "role": "半導體指標"}, {"code": "1519", "role": "重電能源指標"}], "mid": [{"code": ticker_id, "role": "當前主監控標的"}], "down": [{"code": "2317", "role": "電子製造指標"}, {"code": "2881", "role": "金融權值指標"}]}

for k, v in {
    "watchlists": {"核心權值與AI": ["2330", "2317", "2454", "2382"], "重電石化航運": ["1519", "1303", "2603", "2618"], "金融與生技車電": ["2881", "2891", "6446", "2308"]},
    "active_stock": "2330", "tick_history": {}, "last_vol_map": {}, "alert_logs": [], "alert_keys": set(),
}.items():
    st.session_state.setdefault(k, v)

st.sidebar.title("🌲 樹精靈 AI 戰情控制台")
sel_grp = st.sidebar.selectbox("⭐ 選擇自選群組", list(st.session_state["watchlists"].keys()))
cur_wl = st.session_state["watchlists"][sel_grp]
c_a1, c_a2 = st.sidebar.columns([2, 1])
new_c = c_a1.text_input("代號", placeholder="如 1303", label_visibility="collapsed").strip()
if c_a2.button("➕加入") and new_c and new_c not in cur_wl:
    cur_wl.append(new_c)
    st.session_state["active_stock"] = new_c
    st.rerun()

q_map = {"（快速跳轉九大產業指標）": None, "2330 - 台積電 (晶圓代工)": "2330", "2317 - 鴻海 (AI伺服器)": "2317", "2454 - 聯發科 (IC設計)": "2454", "1519 - 華城 (重電綠能)": "1519", "1303 - 南亞 (電子材料/塑膠)": "1303", "2603 - 長榮 (海運航空)": "2603", "2881 - 富邦金 (金融控股)": "2881", "6446 - 藥華藥 (生技新藥)": "6446", "2308 - 台達電 (車用電子)": "2308"}
picked = q_map[st.sidebar.selectbox("快速跳轉產業鏈", list(q_map.keys()))]
if picked and st.session_state["active_stock"] != picked:
    st.session_state["active_stock"] = picked
    st.rerun()

wl_cols = st.sidebar.columns(2)
for i, code in enumerate(cur_wl):
    c_name = get_stock_name(code)
    icon = "🔴" if code == st.session_state["active_stock"] else "📌"
    if wl_cols[i % 2].button(f"{icon} {code} {c_name}", key=f"wl_{code}", use_container_width=True):
        st.session_state["active_stock"] = code
        st.rerun()

del_sel = st.sidebar.selectbox("移除群組內標的", ["(選擇移除)"] + [f"{c} {get_stock_name(c)}" for c in cur_wl])
if del_sel != "(選擇移除)":
    cur_wl.remove(del_sel.split(" ")[0])
    st.rerun()

st.sidebar.divider()
intraday_win = st.sidebar.radio("⏱️ 盤中短線窗口", ["未來 30 分鐘", "未來 60 分鐘"], horizontal=True)
daily_days = st.sidebar.selectbox("波段日線週期(日)", [1, 5, 20], index=1)
auto_refresh = st.sidebar.toggle("盤中每 10 秒自動輪詢", value=True)
prob_th = st.sidebar.slider("🚨 AI 漲幅機率警報 (%)", 55, 90, 70, 5)
big_lots = st.sidebar.number_input("外盤大單門檻 (張)", 5, 5000, 50, 10)
toast_on = st.sidebar.checkbox("觸發時彈出快訊通知", value=True)
stock_id = st.session_state["active_stock"]

def fetch_twse_realtime(tickers):
    uniq = list(dict.fromkeys([t.strip() for t in tickers if t.strip()]))
    if not uniq:
        return {}
    url = f"https://twse.com.tw{'|'.join([f'tse_{t}.tw|otc_{t}.tw' for t in uniq])}&json=1&delay=0"
    res_map = {}
    try:
        data = requests.get(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://twse.com.tw"}, timeout=5, verify=False).json()
        for info in data.get("msgArray", []):
            c = info.get("c")
            if not c:
                continue
            y = safe_float(info.get("y"))
            bp = [float(x) for x in info.get("b", "").split("_") if x and x != "-"][:5]
            bv = [int(x) for x in info.get("g", "").split("_") if x and x != "-"][:5]
            ap = [float(x) for x in info.get("a", "").split("_") if x and x != "-"][:5]
            av = [int(x) for x in info.get("f", "").split("_") if x and x != "-"][:5]
            z = info.get("z", "-")
            curr = float(z) if (z != "-" and safe_float(z) > 0) else (bp[0] if bp else y)
            raw_d = info.get("d", "")
            vol = safe_int(info.get("v"))
            nm = info.get("n") if (info.get("n") and info.get("n") != c) else get_stock_name(c)
            res_map[c] = {
                "code": c, "name": nm, "time": info.get("t", "--:--:--"),
                "date": f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}" if len(raw_d) == 8 else now_tw().strftime("%Y-%m-%d"),
                "open": safe_float(info.get("o")) or curr, "high": safe_float(info.get("h")) or curr, "low": safe_float(info.get("l")) or curr,
                "close": curr, "yesterday": y, "chg": curr - y, "pct": ((curr - y) / y * 100) if y > 0 else 0.0,
                "vol_lots": vol, "vol_shares": vol * 1000, "bp": bp, "bv": bv, "ap": ap, "av": av, "bid_sum": sum(bv), "ask_sum": sum(av),
            }
    except Exception:
        pass
    return res_map

@st.cache_data(ttl=1800)
def fetch_twse_official_chips(ticker_id):
    headers = {"User-Agent": "Mozilla/5.0"}
    f_net, t_net, d_net, m_diff, s_diff, data_date = 0, 0, 0, 0, 0, ""
    try:
        r_inst = requests.get("https://twse.com.tw", headers=headers, timeout=8, verify=False).json()
        for row in r_inst:
            if str(row.get("Code", "")).strip() == ticker_id:
                data_date = str(row.get("Date", "")).strip()
                f_net = safe_int(row.get("ForeignInvestorsIncludeMainlandAreaNetBuySellShares")) // 1000
                t_net = safe_int(row.get("SecuritiesInvestmentTrustNetBuySellShares")) // 1000
                d_net = safe_int(row.get("DealersNetBuySellShares")) // 1000
                break
    except Exception:
        pass
    try:
        r_mg = requests.get("https://twse.com.tw", headers=headers, timeout=8, verify=False).json()
        for row in r_mg:
            if str(row.get("股票代號", "")).strip() == ticker_id:
                m_diff = safe_int(row.get("融資今日餘額")) - safe_int(row.get("融資前日餘額"))
                s_diff = safe_int(row.get("融券今日餘額")) - safe_int(row.get("融券前日餘額"))
                break
    except Exception:
        pass
    if f_net == 0 and t_net == 0 and d_net == 0:
        try:
            r_otc = requests.get("https://tpex.org.tw", headers=headers, timeout=8, verify=False).json()
            for row in r_otc:
                if str(row.get("SecuritiesCompanyCode", "")).strip() == ticker_id:
                    data_date = str(row.get("Date", "")).strip()
                    f_net = safe_int(row.get("ForeignInvestorsNetBuySellShares")) // 1000
                    t_net = safe_int(row.get("InvestmentTrustNetBuySellShares")) // 1000
                    d_net = safe_int(row.get("DealersNetBuySellShares")) // 1000
                    break
        except Exception:
            pass
    if data_date or any([f_net, t_net, d_net, m_diff, s_diff]):
        fmt_d = f"{data_date[:4]}-{data_date[4:6]}-{data_date[6:8]}" if len(data_date) == 8 else now_tw().strftime("%Y-%m-%d")
        return pd.DataFrame([{"最新資料日期": fmt_d, "外資買賣超(張)": f_net, "投信買賣超(張)": t_net, "自營商買賣超(張)": d_net, "三大法人合計(張)": f_net + t_net + d_net, "融資餘額增減(張)": m_diff, "融券餘額增減(張)": s_diff}])
    return pd.DataFrame()

@st.cache_data(ttl=3600)
def fetch_twse_dividends(ticker_id):
    rows = []
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r_div = requests.get("https://twse.com.tw", headers=headers, timeout=8, verify=False).json()
        for item in r_div:
            if str(item.get("公司代號", "")).strip() == ticker_id:
                cash_d = safe_float(item.get("股東配發-盈餘分配之現金股利(元/股)")) + safe_float(item.get("股東配發-法定盈餘公積、資本公積發放之現金(元/股)"))
                stock_d = safe_float(item.get("股東配發-盈餘轉增資配股(元/股)")) + safe_float(item.get("股東配發-法定盈餘公積、資本公積轉增資配股(元/股)"))
                rows.append({
                    "股利所屬年度": str(item.get("股利所屬年度", "-")).strip(),
                    "董事會通過日期": str(item.get("董事會（擬議）通過日期", "-")).strip(),
                    "現金股利(元)": round(cash_d, 2),
                    "股票股利(元)": round(stock_d, 2),
                    "合計股利(元)": round(cash_d + stock_d, 2),
                    "除息交易日": str(item.get("除息交易日", "-")).strip() or "尚未公告/已除息",
                })
    except Exception:
        pass
    if rows:
        return pd.DataFrame(rows).sort_values(by="股利所屬年度", ascending=False).head(12)
    return pd.DataFrame()

def yf_clean(ticker_id, **kwargs):
    for sfx in (".TW", ".TWO"):
        try:
            df = yf.download(f"{ticker_id}{sfx}", progress=False, **kwargs)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                return df.reset_index()
        except Exception:
            continue
    return None

@st.cache_data(ttl=600)
def get_5m_data(ticker_id):
    return yf_clean(ticker_id, period="60d", interval="5m")

@st.cache_data(ttl=900)
def get_daily_data(ticker_id):
    end = now_tw().date() + datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=730)
    df = yf_clean(ticker_id, start=start, end=end)
    if df is not None:
        df["Date"] = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d")
    return df

def run_rf(df, feats, target, lat_df, mask):
    tdf = df.dropna(subset=feats + [target]).copy()
    if len(tdf) < 50:
        return 50.0, {"count": 0, "win_rate": 0, "avg_ret": 0}
    m = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(tdf[feats], (tdf[target] > 0).astype(int))
    bt = tdf[mask.loc[tdf.index]]
    return round(m.predict_proba(lat_df[feats])[0][1] * 100, 1), {
        "count": len(bt), "win_rate": round((bt[target] > 0).mean() * 100, 1) if len(bt) > 0 else 0,
        "avg_ret": round(bt[target].mean() * 100, 2) if len(bt) > 0 else 0,
    }

def parse_rss(q_str):
    items = []
    try:
        root = ET.fromstring(requests.get(f"https://google.com{urllib.parse.quote(q_str)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant", timeout=6).content)
        for it in root.findall(".//item"):
            raw_t = it.find("pubDate").text if it.find("pubDate") is not None else ""
            try:
                dt = parsedate_to_datetime(raw_t).astimezone(TZ_TW)
                ts, tf = dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")
            except Exception:
                ts, tf = 0, raw_t
            items.append({"title": it.find("title").text, "link": it.find("link").text, "source": it.find("source").text if it.find("source") is not None else "財經", "time": tf, "ts": ts})
        items.sort(key=lambda x: x["ts"], reverse=True)
    except Exception:
        pass
    return items[:10]

def compute_all_predictions(rt, ticks, df_5m_in, df_d_in):
    ip, ibt, oratio, vbias, day_vwap_val = 50.0, {"count": 0, "win_rate": 0, "avg_ret": 0}, 0.5, 0.0, 0.0
    day_df, last_trade_day = pd.DataFrame(), ""
    if df_5m_in is not None and len(df_5m_in) >= 80:
        d5 = df_5m_in.copy()
        dt_col = pd.to_datetime(d5.iloc[:, 0])
        d5["TW_DT"] = dt_col.dt.tz_convert(TZ_TW) if dt_col.dt.tz is not None else dt_col
        d5["DateOnly"] = d5["TW_DT"].dt.strftime("%Y-%m-%d")
        last_trade_day = d5["DateOnly"].iloc[-1]
        day_df = d5[d5["DateOnly"] == last_trade_day].copy()

        cum_pv = (day_df["Close"] * day_df["Volume"]).cumsum()
        cum_v = day_df["Volume"].cumsum()
        day_df["Day_VWAP"] = np.where(cum_v > 0, cum_pv / cum_v, day_df["Close"])
        day_vwap_val = float(day_df["Day_VWAP"].iloc[-1])

        d5["R5"], d5["R15"] = d5["Close"].pct_change(), d5["Close"].pct_change(3)
        d5["VS"] = d5["Volume"] / (d5["Volume"].rolling(12).mean() + 1)
        d5["VW"] = (d5["Close"] * d5["Volume"]).rolling(24).sum() / (d5["Volume"].rolling(24).sum() + 1)
        d5["VB"] = (d5["Close"] - d5["VW"]) / (d5["VW"] + 1e-6)
        d5["ST"] = (d5["Close"] - d5["Open"]) / (d5["High"] - d5["Low"] + 1e-6)
        d5["FR"] = d5["Close"].shift(-(6 if "30" in intraday_win else 12)) / d5["Close"] - 1
        f5 = ["R5", "R15", "VS", "VB", "ST"]
        l5 = d5[f5].iloc[[-1]].copy()

        curr_ref_p = rt["close"] if (rt and rt["close"] > 0) else float(day_df["Close"].iloc[-1])
        vbias = (curr_ref_p - day_vwap_val) / (day_vwap_val + 1e-6)
        ol, il = sum(t["raw"] for t in ticks if t["side"] == "外盤"), sum(t["raw"] for t in ticks if t["side"] == "內盤")
        if (ol + il) > 0:
            oratio = ol / (ol + il)
        l5["VB"], l5["ST"] = vbias, np.clip((oratio - 0.5) * 2, -1, 1)
        rp, ibt = run_rf(d5, f5, "FR", l5, (d5["VS"] > 1.5) & (d5["VB"] > 0))
        ip = round(np.clip(rp + (oratio - 0.5) * 16, 5.0, 95.0), 1)

    dd = df_d_in.copy()
    if rt and rt["date"] in dd["Date"].values:
        idx = dd.index[dd["Date"] == rt["date"]][-1]
        dd.loc[idx, ["Open", "High", "Low", "Close"]] = [rt["open"], rt["high"], rt["low"], rt["close"]]
    dd["MA5"], dd["MA20"], dd["MA60"] = dd["Close"].rolling(5).mean(), dd["Close"].rolling(20).mean(), dd["Close"].rolling(60).mean()
    dd["VR"], dd["R1"] = dd["Volume"] / (dd["Volume"].rolling(5).mean() + 1), dd["Close"].pct_change()
    dd["B5"], dd["B20"] = (dd["Close"] - dd["MA5"]) / dd["MA5"], (dd["Close"] - dd["MA20"]) / dd["MA20"]
    dd["FR"] = dd["Close"].shift(-daily_days) / dd["Close"] - 1
    fd = ["R1", "VR", "B5", "B20"]
    dp, dbt = run_rf(dd, fd, "FR", dd.iloc[[-1]], (dd["Close"] > dd["MA20"]) & (dd["VR"] > 1.2))
    return ip, ibt, oratio, vbias, day_vwap_val, day_df, last_trade_day, dd, dp, dbt

df_daily = get_daily_data(stock_id)
if df_daily is None:
    st.error(f"找不到代號 `{stock_id}` 的資料，請確認輸入正確的台股代號。")
    st.stop()

df_5m = get_5m_data(stock_id)
df_chips = fetch_twse_official_chips(stock_id)
df_div = fetch_twse_dividends(stock_id)

meta = ALL_STOCK_META.get(stock_id, {
    "code": stock_id, "name": get_stock_name(stock_id), "full_name": f"{get_stock_name(stock_id)}股份有限公司",
    "market": "台灣上市/上櫃", "industry": "台股產業", "chairman": "-", "ceo": "-", "capital": "-", "address": "-", "website": "-", "biz": "詳見公開資訊觀測站"
})
tree_data = get_chain(stock_id, meta["industry"])
stock_news = parse_rss(f"{stock_id} {meta['name']} 股市")
ind_news = parse_rss(tree_data["kw"])
all_codes = list(dict.fromkeys([stock_id] + cur_wl + [x["code"] for g in ("up", "mid", "down") for x in tree_data[g]]))

def render_card(item, q, prefix):
    c, role, is_cur = item["code"], item["role"], (item["code"] == stock_id)
    nm = q["name"] if q else get_stock_name(c)
    if q:
        clr = "#FF4B4B" if q["chg"] > 0 else ("#00C853" if q["chg"] < 0 else "#AAA")
        bg = "rgba(255,75,75,0.1)" if q["chg"] > 0 else ("rgba(0,200,83,0.1)" if q["chg"] < 0 else "rgba(128,128,128,0.08)")
        st.markdown(f'<div style="border:{"2.5px" if is_cur else "1px"} solid {clr}; background:{bg}; border-radius:8px; padding:8px; margin-bottom:6px;"><small style="color:#999;">{"🎯 [分析中] " if is_cur else ""}{role}</small><div style="display:flex; justify-content:space-between;"><b>{nm} ({c})</b><b style="color:{clr};">{q["close"]:.2f}</b></div><div style="text-align:right; font-size:13px; color:{clr};">{q["chg"]:+.2f} ({q["pct"]:+.2f}%)</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div style="border:1px solid #444; border-radius:8px; padding:8px; margin-bottom:6px;"><small>{role}</small><br><b>{nm} ({c})</b></div>', unsafe_allow_html=True)
    if not is_cur and st.button(f"切換分析 {nm} ({c})", key=f"{prefix}_{c}", use_container_width=True):
        st.session_state["active_stock"] = c
        st.rerun()

def render_chinese_charts(disp_name, rt, day_df, last_trade_day, dd):
    chart_mode = st.radio("📊 走勢圖週期切換（全寬放大檢視）", ["分時走勢（最後交易日）", "日 K 線與均線", "月 K 線長線趨勢"], index=0, horizontal=True)
    if chart_mode == "分時走勢（最後交易日）" and not day_df.empty:
        y_ref = rt["yesterday"] if (rt and rt["yesterday"] > 0) else day_df["Open"].iloc[0]
        y_min, y_max = min(day_df["Close"].min(), y_ref) * 0.996, max(day_df["Close"].max(), y_ref) * 1.004
        t_lbl = day_df["TW_DT"].dt.strftime("%H:%M")
        fig = go.Figure([
            go.Scatter(x=t_lbl, y=day_df["Close"], mode="lines+markers", marker=dict(size=4), line=dict(color="#FF4B4B" if day_df["Close"].iloc[-1] >= y_ref else "#00C853", width=2.5), name="成交價", hovertemplate="時間：%{x}<br>成交價：%{y:.2f} 元<extra></extra>"),
            go.Scatter(x=t_lbl, y=day_df["Day_VWAP"], mode="lines", line=dict(color="#FFA726", width=1.8), name="當日均價線(VWAP)", hovertemplate="時間：%{x}<br>當日均價：%{y:.2f} 元<extra></extra>"),
            go.Scatter(x=t_lbl, y=[y_ref]*len(day_df), mode="lines", line=dict(color="gray", width=1.2, dash="dash"), name=f"昨收參考價 ({y_ref:.2f})", hovertemplate="昨收價：%{y:.2f} 元<extra></extra>")
        ])
        fig.update_layout(title=f"{disp_name} ({stock_id}) — {last_trade_day} 盤中分時走勢圖", xaxis_title="交易時間", yaxis_title="股價 (新台幣/元)", yaxis=dict(range=[y_min, y_max]), xaxis_rangeslider_visible=False, height=400, margin=dict(t=35, b=20, l=20, r=20))
    elif chart_mode == "月 K 線長線趨勢":
        dm = dd.copy()
        dm["YM"] = pd.to_datetime(dm["Date"]).dt.to_period("M").astype(str)
        pm = dm.groupby("YM", as_index=False).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).tail(24)
        fig = go.Figure([go.Candlestick(x=pm["YM"], open=pm["Open"], high=pm["High"], low=pm["Low"], close=pm["Close"], name="月K線", increasing_line_color="red", decreasing_line_color="green")])
        fig.update_layout(title=f"{disp_name} ({stock_id}) — 近 24 個月月 K 線圖", xaxis_title="交易月份", yaxis_title="股價 (新台幣/元)", xaxis_rangeslider_visible=False, height=400, margin=dict(t=35, b=20, l=20, r=20))
    else:
        pdf = dd.tail(90)
        fig = go.Figure([
            go.Candlestick(x=pdf["Date"], open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], name="日K線", increasing_line_color="red", decreasing_line_color="green"),
            go.Scatter(x=pdf["Date"], y=pdf["MA5"], line=dict(color="orange", width=1.2), name="5日均線", hovertemplate="日期：%{x}<br>5日均線：%{y:.2f} 元<extra></extra>"),
            go.Scatter(x=pdf["Date"], y=pdf["MA20"], line=dict(color="blue", width=1.5), name="20日均線(月線)", hovertemplate="日期：%{x}<br>月線：%{y:.2f} 元<extra></extra>"),
            go.Scatter(x=pdf["Date"], y=pdf["MA60"], line=dict(color="purple", width=1.5), name="60日均線(季線)", hovertemplate="日期：%{x}<br>季線：%{y:.2f} 元<extra></extra>"),
        ])
        fig.update_layout(title=f"{disp_name} ({stock_id}) — 日 K 線與均線圖", xaxis_title="交易日期", yaxis_title="股價 (新台幣/元)", xaxis_rangeslider_visible=False, height=400, margin=dict(t=35, b=20, l=20, r=20))
    st.plotly_chart(fig, use_container_width=True)

@st.fragment(run_every=(10 if auto_refresh else None))
def live_cockpit():
    quotes = fetch_twse_realtime(all_codes)
    rt = quotes.get(stock_id)
    disp_name = rt["name"] if (rt and rt["name"] != stock_id) else meta["name"]
    ticks = st.session_state["tick_history"].setdefault(stock_id, [])
    burst = 0
    if rt and rt["vol_lots"] > 0:
        pv = st.session_state["last_vol_map"].get(stock_id)
        if pv is None:
            ticks.insert(0, {"時間": rt["time"], "成交價": f"{rt['close']:.2f}", "單量(張)": 0, "raw": 0, "side": "基準", "盤別": "基準點", "總量(張)": f"{rt['vol_lots']:,}"})
        elif rt["vol_lots"] > pv:
            diff = rt["vol_lots"] - pv
            a1, b1 = (rt["ap"][0] if rt["ap"] else rt["close"]), (rt["bp"][0] if rt["bp"] else rt["close"])
            side, lbl, burst = ("外盤", "🔴 外盤(買)", diff) if rt["close"] >= a1 else (("內盤", "🟢 內盤(賣)", 0) if rt["close"] <= b1 else ("中性", "⚪ 中性", 0))
            ticks.insert(0, {"時間": rt["time"], "成交價": f"{rt['close']:.2f}", "單量(張)": diff, "raw": diff, "side": side, "盤別": lbl, "總量(張)": f"{rt['vol_lots']:,}"})
            st.session_state["tick_history"][stock_id] = ticks[:30]
        st.session_state["last_vol_map"][stock_id] = rt["vol_lots"]

    ip, ibt, oratio, vbias, day_vwap_val, day_df, last_trade_day, dd, dp, dbt = compute_all_predictions(rt, ticks, df_5m, df_daily)
    lat_d = dd.iloc[-1]
    f_val = int(df_chips["外資買賣超(張)"].iloc[-1]) if not df_chips.empty else 0
    t_val = int(df_chips["投信買賣超(張)"].iloc[-1]) if not df_chips.empty else 0
    m_val = int(df_chips["融資餘額增減(張)"].iloc[-1]) if not df_chips.empty else 0

    tw_now_str = now_tw().strftime("%Y-%m-%d %H:%M:%S")
    today_tag = now_tw().strftime("%Y-%m-%d")
    mkt_time = f"{rt['date']} {rt['time']}" if (rt and rt["time"] != "--:--:--") else f"休市/盤後（台灣時間 {tw_now_str}）"
    cand_alerts = []
    if ip >= prob_th or dp >= prob_th:
        cand_alerts.append((f"{today_tag}_{stock_id}_prob", f"🔥 **AI 機率警報**：{disp_name}({stock_id}) {intraday_win}上漲機率 **{ip}%**（波段 {dp}%），突破 {prob_th}%！"))
    if burst >= big_lots:
        cand_alerts.append((f"{today_tag}_{stock_id}_burst_{rt['time']}", f"⚡ **外盤大單警報**：{disp_name}({stock_id}) 湧入 **{burst:,} 張** 外盤買單（價 {rt['close']:.2f}），突破 {big_lots} 張！"))
    for a_key, msg in cand_alerts:
        st.error(msg)
        if a_key not in st.session_state["alert_keys"]:
            st.session_state["alert_keys"].add(a_key)
            st.session_state["alert_logs"] = ([f"[{tw_now_str}] {msg}"] + st.session_state["alert_logs"])[:20]
            if toast_on:
                st.toast(msg, icon="🚨")

    cp = rt["close"] if rt else lat_d["Close"]
    chg = rt["chg"] if rt else (cp - dd["Close"].iloc[-2])
    pct = rt["pct"] if rt else (chg / dd["Close"].iloc[-2] * 100)
    st.markdown(f"### 📌 {disp_name} ({stock_id}) ｜ `{tree_data['name']}` ｜ {mkt_time}")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("證交所即時價", f"{cp:.2f}", f"{chg:+.2f} ({pct:+.2f}%)")
    k2.metric("當日累積量", f"{(rt['vol_lots'] if rt else int(lat_d['Volume']/1000)):,} 張")
    k3.metric(f"⚡ {intraday_win}上漲機率", f"{ip}%", f"分時勝率 {ibt['win_rate']}%")
    k4.metric(f"📈 未來 {daily_days} 日波段機率", f"{dp}%", f"日線勝率 {dbt['win_rate']}%")
    k5.metric("最新外資 / 投信", f"{f_val:+,} / {t_val:+,}張", f"融資增減 {m_val:+,}張")

    with st.expander("🤖 點擊查看 / 收合【AI 計算預測走勢原因深度解析】", expanded=True):
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**1. 盤中分時量價依據（決定 30~60 分鐘短線機率）**")
            st.write(f"- **當日均價線 (VWAP)**：`{day_vwap_val:.2f}` 元（目前現價乖離 `{vbias*100:+.2f}%`，{'站上均價線偏多' if vbias >= 0 else '跌破均價線承壓'}）")
            st.write(f"- **即時內外盤力道**：主動外盤買盤佔比 **{oratio*100:.0f}%**（歷史同型態放量樣本 `{ibt['count']}` 次，平均短線報酬 `{ibt['avg_ret']:+.2f}%`）")
        with r2:
            st.markdown(f"**2. 日線均線與籌碼依據（決定未來 {daily_days} 日波段機率）**")
            ma20_v = lat_d["MA20"] if pd.notna(lat_d["MA20"]) else cp
            st.write(f"- **月線 (20MA) 趨勢**：目前 `{cp:.2f}` 元 vs 月線 `{ma20_v:.2f}` 元（{'多頭支撐之上' if cp >= ma20_v else '位於月線反壓之下'}，量比 `{lat_d['VR']:.2f} 倍`）")
            st.write(f"- **法人與散戶動向**：外資 `{f_val:+,} 張`、投信 `{t_val:+,} 張`、融資 `{m_val:+,} 張`（{'法人偏多買超' if (f_val + t_val) > 0 else '法人調節賣超'}）")

    render_chinese_charts(disp_name, rt, day_df, last_trade_day, dd)

    cb, ct = st.columns(2)
    with cb:
        st.markdown("#### 📋 最佳五檔委買賣")
        if rt and (rt["bp"] or rt["ap"]):
            bp, bv, ap, av = rt["bp"] + [None]*5, rt["bv"] + [None]*5, rt["ap"] + [None]*5, rt["av"] + [None]*5
            st.dataframe(pd.DataFrame([{"買量": bv[i] or "-", "委買": f"{bp[i]:.2f}" if bp[i] else "-", "委賣": f"{ap[i]:.2f}" if ap[i] else "-", "賣量": av[i] or "-"} for i in range(5)]), hide_index=True, use_container_width=True)
        else:
            st.info("非交易時段或暫無五檔揭示數據")
    with ct:
        st.markdown("#### ⏱️ 盤中即時成交明細")
        if ticks:
            st.dataframe(pd.DataFrame(ticks)[["時間", "成交價", "單量(張)", "盤別", "總量(張)"]], hide_index=True, use_container_width=True, height=215)
        else:
            st.info("休市期間或等待盤中撮合更新...")

    st.divider()
    st.markdown(f"### 🌲 產業供應鏈上下游即時地圖：{tree_data['name']}")
    for col_obj, grp_key, title in zip(st.columns(3), ("up", "mid", "down"), ("⬅️ 上游供應商", "🎯 中游核心製造", "➡️ 下游應用通路")):
        with col_obj:
            st.markdown(f"#### {title}")
            for it in tree_data[grp_key]:
                render_card(it, quotes.get(it["code"]), grp_key)

    st.divider()
    c_wl, c_al = st.columns([1.4, 1.1])
    with c_wl:
        st.markdown(f"#### ⭐ {sel_grp} — 即時行情總覽")
        rows = [{"代號": w, "名稱": quotes[w]["name"], "成交價": f"{quotes[w]['close']:.2f}", "漲跌": f"{quotes[w]['chg']:+.2f}", "漲跌幅": f"{quotes[w]['pct']:+.2f}%", "總量": f"{quotes[w]['vol_lots']:,}"} for w in cur_wl if w in quotes]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    with c_al:
        st.markdown("#### 🚨 盤中條件警報紀錄（已開啟防重複洗版）")
        for lg in st.session_state["alert_logs"] or [f"監控中：漲幅機率 ≥ {prob_th}% 或外盤大單 ≥ {big_lots} 張"]:
            st.markdown(f"- {lg}")

live_cockpit()
st.divider()

t_news, t_chips, t_intro, t_div = st.tabs(["📰 個股與產業即時新聞", "🏦 三大法人與融資融券", "🏢 個股基本資料簡介", "💰 歷年股利分派紀錄"])
with t_news:
    for col_n, title_n, n_list, clr_n in zip(st.columns(2), (f"📌 個股新聞：{meta['name']} ({stock_id})", f"🏭 產業動態：{tree_data['name']}"), (stock_news, ind_news), ("#FF4B4B", "#1E88E5")):
        with col_n:
            st.markdown(f"#### {title_n}")
            if n_list:
                for n in n_list:
                    st.markdown(f'<div style="border-left:3px solid {clr_n}; padding-left:10px; margin-bottom:10px;"><small>🕒 {n["time"]} ｜ {n["source"]}</small><br><a href="{n["link"]}" target="_blank" style="text-decoration:none; font-weight:600;">{n["title"]}</a></div>', unsafe_allow_html=True)
            else:
                st.info("暫無最新相關新聞")

with t_chips:
    if not df_chips.empty:
        st.markdown(f"#### 🏦 {meta['name']} ({stock_id}) 證交所官方最新三大法人與信用交易明細")
        st.dataframe(df_chips, hide_index=True, use_container_width=True)
        fv, tv, dv = int(df_chips["外資買賣超(張)"].iloc[-1]), int(df_chips["投信買賣超(張)"].iloc[-1]), int(df_chips["自營商買賣超(張)"].iloc[-1])
        mv, sv = int(df_chips["融資餘額增減(張)"].iloc[-1]), int(df_chips["融券餘額增減(張)"].iloc[-1])
        fig_c = go.Figure([go.Bar(x=["外資", "投信", "自營商", "融資增減", "融券增減"], y=[fv, tv, dv, mv, sv], marker_color=["royalblue", "crimson", "seagreen", "darkorange", "purple"])])
        fig_c.update_layout(title="最新交易日籌碼進出結構對比（單位：張）", yaxis_title="張數", height=300, margin=dict(t=35, b=15))
        st.plotly_chart(fig_c, use_container_width=True)
    else:
        st.info("暫無該檔標的近期三大法人交易明細。")

with t_intro:
    st.markdown(f"### 🏢 {meta['full_name'] or meta['name']} ({stock_id}) 公司基本資料簡介")
    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.write(f"- **股票代號與簡稱**：`{stock_id}` {meta['name']}")
        st.write(f"- **掛牌市場別**：{meta['market']}")
        st.write(f"- **所屬產業類別**：{meta['industry']}")
        st.write(f"- **歸屬供應鏈地圖**：{tree_data['name']}")
    with col_i2:
        st.write(f"- **董事長**：{meta['chairman']} ｜ **總經理**：{meta['ceo']}")
        st.write(f"- **實收資本額**：{meta['capital']} 元")
        st.write(f"- **公司地址**：{meta['address']}")
        st.write(f"- **官方網站**：{meta['website']}")
    st.markdown("**📋 主要經營業務範疇：**")
    st.info(meta["biz"])

with t_div:
    st.markdown(f"### 💰 {meta['name']} ({stock_id}) 歷年股利分派紀錄（證交所官方資料）")
    if not df_div.empty:
        st.dataframe(df_div, hide_index=True, use_container_width=True)
    else:
        st.info("近年度暫無股利分派公開紀錄或資料查詢中。")
