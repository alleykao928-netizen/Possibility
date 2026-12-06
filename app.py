import datetime
from email.utils import parsedate_to_datetime
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import urllib3
import yfinance as yf

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
st.set_page_config(page_title="台股樹精靈 AI 戰情室", layout="wide")
st.markdown('<meta name="google" content="notranslate">', unsafe_allow_html=True)

TZ_TW = datetime.timezone(datetime.timedelta(hours=8))
def now_tw():
    return datetime.datetime.now(TZ_TW)

def safe_int(v):
    try:
        return int(float(str(v).replace(",", "").strip()))
    except Exception:
        return 0

def safe_float(v):
    try:
        return float(str(v).replace(",", "").strip())
    except Exception:
        return 0.0

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

CORE_NAMES = {
    "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2382": "廣達", "3231": "緯創", "6669": "緯穎",
    "3017": "奇鋐", "3324": "雙鴻", "2383": "台光電", "3533": "嘉澤", "3583": "辛耘", "6187": "萬潤",
    "6488": "環球晶", "1560": "中砂", "2303": "聯電", "3711": "日月光投控", "3034": "聯詠", "2449": "京元電子",
    "3443": "創意", "3035": "智原", "3661": "世芯-KY", "2379": "瑞昱", "6239": "力成", "2344": "華邦電",
    "2356": "英業達", "2357": "華碩", "1519": "華城", "1513": "中興電", "1503": "士電", "1504": "東元",
    "1609": "大亞", "1605": "華新", "9958": "世紀鋼", "6806": "森崴能源", "2308": "台達電", "2603": "長榮",
    "2609": "陽明", "2615": "萬海", "2606": "裕民", "2637": "慧洋-KY", "2618": "長榮航", "2610": "華航",
    "2208": "台船", "2636": "台驊投控", "5608": "四維航", "2881": "富邦金", "2882": "國泰金", "2891": "中信金",
    "2886": "兆豐金", "2892": "第一金", "5880": "合庫金", "2884": "玉山金", "2885": "元大金", "2883": "凱基金",
    "6446": "藥華藥", "6472": "保瑞", "1795": "美時", "4743": "合一", "1760": "寶齡富錦", "4128": "中天",
    "3665": "貿聯-KY", "2355": "敬鵬", "3552": "同致", "1536": "和大", "1319": "東陽", "2201": "裕隆",
    "2207": "和泰車", "2206": "三陽工業", "1301": "台塑", "1303": "南亞", "1326": "台化", "6505": "台塑化",
    "1402": "遠東新", "2002": "中鋼", "1101": "台泥", "1216": "統一", "2912": "統一超", "2412": "中華電",
    "3045": "台灣大", "4904": "遠傳", "0050": "元大台灣50", "0056": "元大高股息", "00878": "國泰永續高股息",
}

def load_all_tw_stocks_info():
    """若已成功載入則存於 session_state，避免空字典被快取鎖死"""
    if "tw_meta_db" in st.session_state and len(st.session_state["tw_meta_db"]) > 100:
        return st.session_state["tw_meta_db"]
    info_map = {}
    for url, is_tse in [("https://twse.com.tw", True), ("https://tpex.org.tw", False)]:
        try:
            res = requests.get(url, headers=BROWSER_HEADERS, timeout=10, verify=False)
            if res.status_code == 200:
                for row in res.json():
                    c = str(row.get("公司代號" if is_tse else "SecuritiesCompanyCode", "")).strip()
                    if c and c not in info_map:
                        info_map[c] = {
                            "code": c,
                            "name": str(row.get("公司簡稱" if is_tse else "CompanyAbbreviation", c)).strip(),
                            "full_name": str(row.get("公司名稱" if is_tse else "CompanyName", "")).strip(),
                            "market": "台灣證券交易所 (上市)" if is_tse else "證券櫃檯買賣中心 (上櫃)",
                            "industry": str(row.get("產業別" if is_tse else "SecuritiesIndustryCode", "台股產業")).strip(),
                            "chairman": str(row.get("董事長" if is_tse else "Chairman", "-")).strip(),
                            "ceo": str(row.get("總經理" if is_tse else "GeneralManager", "-")).strip(),
                            "capital": str(row.get("實收資本額" if is_tse else "PaidinCapitalNTDollars", "-")).strip(),
                            "address": str(row.get("住址" if is_tse else "Address", "-")).strip(),
                            "biz": str(row.get("主要經營業務" if is_tse else "MainBusiness", "詳見公開資訊觀測站")).strip(),
                        }
        except Exception:
            pass
    if len(info_map) > 100:
        st.session_state["tw_meta_db"] = info_map
    return info_map

ALL_STOCK_META = load_all_tw_stocks_info()

def get_stock_name(code):
    if code in ALL_STOCK_META and ALL_STOCK_META[code]["name"]:
        return ALL_STOCK_META[code]["name"]
    return CORE_NAMES.get(code, code)

INDUSTRY_CHAINS = [
    {"name": "晶圓代工與先進製程", "kw": "半導體 晶圓代工 CoWoS", "up": [{"code": "3583", "role": "濕製程設備"}, {"code": "6187", "role": "CoWoS設備"}, {"code": "6488", "role": "矽晶圓"}], "mid": [{"code": "2330", "role": "晶圓代工龍頭"}, {"code": "2303", "role": "成熟製程"}], "down": [{"code": "2454", "role": "IC設計"}, {"code": "3711", "role": "先進封測"}]},
    {"name": "AI 伺服器與雲端硬體", "kw": "AI伺服器 水冷散熱 ODM", "up": [{"code": "3017", "role": "AI散熱"}, {"code": "3324", "role": "水冷板"}, {"code": "2383", "role": "高頻CCL"}], "mid": [{"code": "2317", "role": "AI機櫃組裝"}, {"code": "2382", "role": "AI伺服器"}], "down": [{"code": "3231", "role": "AI運算"}, {"code": "6669", "role": "資料中心"}]},
    {"name": "重電設備與綠能儲能", "kw": "重電 台電強韌電網 儲能", "up": [{"code": "1609", "role": "高壓電纜"}, {"code": "9958", "role": "離岸風電"}], "mid": [{"code": "1519", "role": "高壓變壓器"}, {"code": "1513", "role": "重電微電網"}], "down": [{"code": "1504", "role": "工業馬達"}, {"code": "6806", "role": "再生能源"}]},
    {"name": "海運貨櫃與航空物流", "kw": "貨櫃航運 運價指數 航空貨運", "up": [{"code": "2208", "role": "造船工程"}, {"code": "2636", "role": "海空承攬"}], "mid": [{"code": "2603", "role": "貨櫃龍頭"}, {"code": "2609", "role": "貨櫃航運"}], "down": [{"code": "2606", "role": "散裝船運"}, {"code": "2618", "role": "航空貨運"}]},
    {"name": "台灣金融控股業", "kw": "金控 獲利 央行利率 金融股", "up": [{"code": "2886", "role": "官股企金"}, {"code": "2892", "role": "官股銀行"}], "mid": [{"code": "2881", "role": "壽險銀行"}, {"code": "2882", "role": "大型壽險"}], "down": [{"code": "2891", "role": "消金財管"}, {"code": "2884", "role": "數位金融"}]},
    {"name": "塑膠石化與電子材料", "kw": "台塑四寶 銅箔基板 石化", "up": [{"code": "1301", "role": "石化上游"}, {"code": "6505", "role": "煉油烯烴"}], "mid": [{"code": "1303", "role": "電子材料塑膠"}, {"code": "1326", "role": "化纖芳香烴"}], "down": [{"code": "2383", "role": "銅箔基板"}, {"code": "1402", "role": "聚酯紡織"}]},
]

def get_chain(ticker_id, fb="台股產業"):
    for c in INDUSTRY_CHAINS:
        if ticker_id in [x["code"] for g in ("up", "mid", "down") for x in c[g]]:
            return c
    return {"name": f"{fb} 關聯供應鏈", "kw": f"{fb} 台灣股市", "up": [{"code": "2330", "role": "半導體指標"}], "mid": [{"code": ticker_id, "role": "主監控標的"}], "down": [{"code": "2317", "role": "電子製造指標"}]}

for k, v in {"watchlists": {"核心追蹤": ["2330", "2317", "1303", "2603", "1519", "2881"]}, "active_stock": "2330", "tick_history": {}, "last_vol_map": {}, "alert_logs": [], "alert_keys": set()}.items():
    st.session_state.setdefault(k, v)

st.sidebar.title("🌲 樹精靈 AI 戰情控制台")
cur_wl = st.session_state["watchlists"]["核心追蹤"]
c_a1, c_a2 = st.sidebar.columns([2, 1])
new_c = c_a1.text_input("代號", placeholder="輸入代號如 1303", label_visibility="collapsed").strip()
if c_a2.button("➕加入") and new_c:
    if new_c not in cur_wl:
        cur_wl.append(new_c)
    st.session_state["active_stock"] = new_c
    st.rerun()

wl_cols = st.sidebar.columns(2)
for i, code in enumerate(cur_wl):
    if wl_cols[i % 2].button(f"{'🔴' if code == st.session_state['active_stock'] else '📌'} {code} {get_stock_name(code)}", key=f"wl_{code}", use_container_width=True):
        st.session_state["active_stock"] = code
        st.rerun()

intraday_win = st.sidebar.radio("⏱️ 盤中短線窗口", ["未來 30 分鐘", "未來 60 分鐘"], horizontal=True)
daily_days = st.sidebar.selectbox("波段日線週期(日)", [1, 5, 20], index=1)
auto_refresh = st.sidebar.toggle("盤中每 10 秒自動輪詢", value=True)
prob_th = st.sidebar.slider("🚨 AI 漲幅機率警報 (%)", 55, 90, 70, 5)
big_lots = st.sidebar.number_input("外盤大單門檻 (張)", 5, 5000, 50, 10)
stock_id = st.session_state["active_stock"]

def fetch_twse_realtime(tickers):
    uniq = list(dict.fromkeys([t.strip() for t in tickers if t.strip()]))
    url = f"https://twse.com.tw{'|'.join([f'tse_{t}.tw|otc_{t}.tw' for t in uniq])}&json=1&delay=0"
    res_map = {}
    try:
        data = requests.get(url, headers={**BROWSER_HEADERS, "Referer": "https://twse.com.tw"}, timeout=5, verify=False).json()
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
            raw_d, vol = info.get("d", ""), safe_int(info.get("v"))
            nm = info.get("n") if (info.get("n") and info.get("n") != c) else get_stock_name(c)
            res_map[c] = {
                "code": c, "name": nm, "time": info.get("t", "--:--:--"),
                "date": f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}" if len(raw_d) == 8 else now_tw().strftime("%Y-%m-%d"),
                "open": safe_float(info.get("o")) or curr, "high": safe_float(info.get("h")) or curr, "low": safe_float(info.get("l")) or curr,
                "close": curr, "yesterday": y, "chg": curr - y, "pct": ((curr - y) / y * 100) if y > 0 else 0.0,
                "vol_lots": vol, "bp": bp, "bv": bv, "ap": ap, "av": av,
            }
    except Exception:
        pass
    return res_map

def fetch_twse_official_chips(ticker_id):
    """雙軌抓取三大法人與融資融券：優先證交所 OpenAPI，若海外機房受限自動切換 FinMind 備援"""
    f_net, t_net, d_net, m_diff, s_diff, data_date = 0, 0, 0, 0, 0, ""
    try:
        r = requests.get("https://twse.com.tw", headers=BROWSER_HEADERS, timeout=8, verify=False)
        if r.status_code == 200:
            for row in r.json():
                if str(row.get("Code", row.get("證券代號", ""))).strip() == ticker_id:
                    data_date = str(row.get("Date", row.get("日期", ""))).strip()
                    for k, v in row.items():
                        if ("Foreign" in k or "外資" in k) and ("Net" in k or "買賣超" in k):
                            f_net = safe_int(v) // 1000
                        elif ("Trust" in k or "投信" in k) and ("Net" in k or "買賣超" in k):
                            t_net = safe_int(v) // 1000
                        elif ("Dealer" in k or "自營商" in k) and ("Net" in k or "買賣超" in k):
                            d_net = safe_int(v) // 1000
                    break
    except Exception:
        pass

    try:
        r_m = requests.get("https://twse.com.tw", headers=BROWSER_HEADERS, timeout=8, verify=False)
        if r_m.status_code == 200:
            for row in r_m.json():
                if str(row.get("股票代號", row.get("Code", ""))).strip() == ticker_id:
                    m_diff = safe_int(row.get("融資今日餘額", 0)) - safe_int(row.get("融資前日餘額", 0))
                    s_diff = safe_int(row.get("融券今日餘額", 0)) - safe_int(row.get("融券前日餘額", 0))
                    break
    except Exception:
        pass

    # 若證交所阻擋海外 IP 導致全為 0，啟動 FinMind 備援接口抓取近 10 日最新一筆有效籌碼
    if f_net == 0 and t_net == 0 and d_net == 0:
        try:
            start_d = (now_tw().date() - datetime.timedelta(days=12)).strftime("%Y-%m-%d")
            fm_r = requests.get("https://finmindtrade.com", params={"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": ticker_id, "start_date": start_d}, timeout=8).json()
            if fm_r.get("status") == 200 and fm_r.get("data"):
                df_fm = pd.DataFrame(fm_r["data"])
                latest_d = df_fm["date"].max()
                data_date = latest_d
                sub = df_fm[df_fm["date"] == latest_d]
                for _, r_row in sub.iterrows():
                    nm = str(r_row.get("name", ""))
                    net_lots = (safe_int(r_row.get("buy")) - safe_int(r_row.get("sell"))) // 1000
                    if "Foreign" in nm:
                        f_net += net_lots
                    elif "Investment_Trust" in nm:
                        t_net += net_lots
                    elif "Dealer" in nm:
                        d_net += net_lots
        except Exception:
            pass

    if m_diff == 0 and s_diff == 0:
        try:
            start_d = (now_tw().date() - datetime.timedelta(days=12)).strftime("%Y-%m-%d")
            fm_m = requests.get("https://finmindtrade.com", params={"dataset": "TaiwanStockMarginPurchaseShortSale", "data_id": ticker_id, "start_date": start_d}, timeout=8).json()
            if fm_m.get("status") == 200 and fm_m.get("data"):
                last_m = fm_m["data"][-1]
                m_diff = safe_int(last_m.get("MarginPurchaseTodayBalance")) - safe_int(last_m.get("MarginPurchaseYesterdayBalance"))
                s_diff = safe_int(last_m.get("ShortSaleTodayBalance")) - safe_int(last_m.get("ShortSaleYesterdayBalance"))
        except Exception:
            pass

    fmt_d = f"{data_date[:4]}-{data_date[4:6]}-{data_date[6:8]}" if len(data_date) == 8 else (data_date or "最新交易日")
    return pd.DataFrame([{"資料日期": fmt_d, "外資(張)": f_net, "投信(張)": t_net, "自營商(張)": d_net, "法人合計(張)": f_net + t_net + d_net, "融資增減(張)": m_diff, "融券增減(張)": s_diff}])

@st.cache_data(ttl=3600)
def fetch_twse_dividends(ticker_id):
    for sfx in (".TW", ".TWO"):
        try:
            divs = yf.Ticker(f"{ticker_id}{sfx}").dividends
            if divs is not None and not divs.empty:
                df_d = divs.reset_index()
                df_d.columns = ["除息日期", "現金股利(元)"]
                df_d["所屬年度"] = pd.to_datetime(df_d["除息日期"]).dt.year.astype(str)
                df_d["除息日期"] = pd.to_datetime(df_d["除息日期"]).dt.strftime("%Y-%m-%d")
                df_d["現金股利(元)"] = df_d["現金股利(元)"].round(2)
                return df_d[["所屬年度", "除息日期", "現金股利(元)"]].iloc[::-1].head(15)
        except Exception:
            continue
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
    df = yf_clean(ticker_id, start=end - datetime.timedelta(days=730), end=end)
    if df is not None:
        df["Date"] = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d")
    return df

    """改用全球穩定不封鎖的 Yahoo Finance 除息數據，精準計算歷年股利"""
    for sfx in (".TW", ".TWO"):
        try:
            divs = yf.Ticker(f"{ticker_id}{sfx}").dividends
            if divs is not None and not divs.empty:
                df_d = divs.reset_index()
                df_d.columns = ["除息日期", "現金股利(元)"]
                df_d["所屬年度"] = pd.to_datetime(df_d["除息日期"]).dt.year.astype(str)
                df_d["除息日期"] = pd.to_datetime(df_d["除息日期"]).dt.strftime("%Y-%m-%d")
                df_d["現金股利(元)"] = df_d["現金股利(元)"].round(2)
                return df_d[["所屬年度", "除息日期", "現金股利(元)"]].iloc[::-1].head(15)
        except Exception:
            continue
    return pd.DataFrame()

@st.cache_data(ttl=86400)
def get_yf_profile(ticker_id):
    """直接解析 Yahoo 奇摩股市繁體中文公司資料頁，取得完整中文簡介與董監事"""
    for sfx in (".TW", ".TWO"):
        try:
            url = f"https://yahoo.com{ticker_id}{sfx}/profile"
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=8)
            if resp.status_code == 200 and "董事長" in resp.text:
                tables = pd.read_html(resp.text)
                kv = {}
                for tbl in tables:
                    if tbl.shape[1] >= 2:
                        for _, r in tbl.iterrows():
                            kv[str(r[0]).strip()] = str(r[1]).strip()
                if kv:
                    return {
                        "full_name": kv.get("公司名稱", ""),
                        "industry": kv.get("產業類別", "台股產業"),
                        "market": "台灣證券交易所 (上市)" if sfx == ".TW" else "證券櫃檯買賣中心 (上櫃)",
                        "chairman": kv.get("董事長", "-"),
                        "ceo": kv.get("總經理", "-"),
                        "capital": kv.get("實收資本額", "-"),
                        "biz": kv.get("主要經營業務", "詳見公開資訊觀測站"),
                    }
        except Exception:
            continue
    return {}

    """若證交所基本資料未抓到，自動由 Yahoo 財經取得公司基本資料備援"""
    for sfx in (".TW", ".TWO"):
        try:
            info = yf.Ticker(f"{ticker_id}{sfx}").info
            if info and info.get("longName"):
                return {
                    "full_name": info.get("longName", ""),
                    "industry": f"{info.get('sector', '')} / {info.get('industry', '')}",
                    "market": "台灣上市" if sfx == ".TW" else "台灣上櫃",
                    "capital": f"市值約 {info.get('marketCap', 0):,}",
                    "biz": info.get("longBusinessSummary", "詳見公開資訊觀測站"),
                }
        except Exception:
            continue
    return {}

def run_rf(df, feats, target, lat_df, mask):
    tdf = df.dropna(subset=feats + [target]).copy()
    if len(tdf) < 50:
        return 50.0, {"count": 0, "win_rate": 0, "avg_ret": 0}
    m = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(tdf[feats], (tdf[target] > 0).astype(int))
    bt = tdf[mask.loc[tdf.index]]
    return round(m.predict_proba(lat_df[feats])[0][1] * 100, 1), {"count": len(bt), "win_rate": round((bt[target] > 0).mean() * 100, 1) if len(bt) > 0 else 0, "avg_ret": round(bt[target].mean() * 100, 2) if len(bt) > 0 else 0}

def compute_all_predictions(rt, ticks, df_5m_in, df_d_in):
    ip, ibt, oratio, vbias, day_vwap_val, day_df, last_day = 50.0, {"count": 0, "win_rate": 0, "avg_ret": 0}, 0.5, 0.0, 0.0, pd.DataFrame(), ""
    if df_5m_in is not None and len(df_5m_in) >= 80:
        d5 = df_5m_in.copy()
        dt_col = pd.to_datetime(d5.iloc[:, 0])
        d5["TW_DT"] = dt_col.dt.tz_convert(TZ_TW) if dt_col.dt.tz is not None else dt_col
        d5["DateOnly"] = d5["TW_DT"].dt.strftime("%Y-%m-%d")
        last_day = d5["DateOnly"].iloc[-1]
        day_df = d5[d5["DateOnly"] == last_day].copy()
        cum_v = day_df["Volume"].cumsum()
        day_df["Day_VWAP"] = np.where(cum_v > 0, (day_df["Close"] * day_df["Volume"]).cumsum() / cum_v, day_df["Close"])
        day_df["Intraday_BIAS"] = (day_df["Close"] - day_df["Day_VWAP"]) / (day_df["Day_VWAP"] + 1e-6) * 100
        day_vwap_val = float(day_df["Day_VWAP"].iloc[-1])

        d5["R5"], d5["R15"] = d5["Close"].pct_change(), d5["Close"].pct_change(3)
        d5["VS"] = d5["Volume"] / (d5["Volume"].rolling(12).mean() + 1)
        d5["VW"] = (d5["Close"] * d5["Volume"]).rolling(24).sum() / (d5["Volume"].rolling(24).sum() + 1)
        d5["VB"] = (d5["Close"] - d5["VW"]) / (d5["VW"] + 1e-6)
        d5["ST"] = (d5["Close"] - d5["Open"]) / (d5["High"] - d5["Low"] + 1e-6)
        d5["FR"] = d5["Close"].shift(-(6 if "30" in intraday_win else 12)) / d5["Close"] - 1
        f5 = ["R5", "R15", "VS", "VB", "ST"]
        l5 = d5[f5].iloc[[-1]].copy()
        curr_p = rt["close"] if (rt and rt["close"] > 0) else float(day_df["Close"].iloc[-1])
        vbias = (curr_p - day_vwap_val) / (day_vwap_val + 1e-6)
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
    dd["MA5"], dd["MA20"] = dd["Close"].rolling(5).mean(), dd["Close"].rolling(20).mean()
    dd["BIAS5"] = (dd["Close"] - dd["MA5"]) / (dd["MA5"] + 1e-6) * 100
    dd["BIAS20"] = (dd["Close"] - dd["MA20"]) / (dd["MA20"] + 1e-6) * 100
    dd["VR"], dd["R1"] = dd["Volume"] / (dd["Volume"].rolling(5).mean() + 1), dd["Close"].pct_change()
    dd["FR"] = dd["Close"].shift(-daily_days) / dd["Close"] - 1
    dp, dbt = run_rf(dd, ["R1", "VR", "BIAS5", "BIAS20"], "FR", dd.iloc[[-1]], (dd["Close"] > dd["MA20"]) & (dd["VR"] > 1.2))
    return ip, ibt, oratio, vbias, day_vwap_val, day_df, last_day, dd, dp, dbt

def render_mobile_friendly_charts(disp_name, rt, day_df, last_day, dd):
    mode = st.radio("📊 走勢圖與乖離率副圖切換（支援雙指手勢/滑鼠滾輪縮放）", ["分時走勢 + 均價乖離率", "日 K 線 + 20日乖離率", "月 K 線長線趨勢"], index=0, horizontal=True)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.7, 0.3], subplot_titles=("價格走勢", "乖離率 BIAS (%)"))

    if mode == "分時走勢 + 均價乖離率" and not day_df.empty:
        y_ref = rt["yesterday"] if (rt and rt["yesterday"] > 0) else day_df["Open"].iloc[0]
        t_lbl = day_df["TW_DT"].dt.strftime("%H:%M")
        fig.add_trace(go.Scatter(x=t_lbl, y=day_df["Close"], mode="lines", line=dict(color="#FF4B4B" if day_df["Close"].iloc[-1] >= y_ref else "#00C853", width=2.2), name="成交價"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t_lbl, y=day_df["Day_VWAP"], mode="lines", line=dict(color="#FFA726", width=1.6), name="當日均價線"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t_lbl, y=[y_ref]*len(day_df), mode="lines", line=dict(color="gray", width=1, dash="dash"), name=f"昨收({y_ref:.1f})"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t_lbl, y=day_df["Intraday_BIAS"], mode="lines", line=dict(color="#29B6F6", width=1.5), name="均價乖離率(%)"), row=2, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=2, col=1)
    elif mode == "月 K 線長線趨勢":
        dm = dd.copy()
        dm["YM"] = pd.to_datetime(dm["Date"]).dt.to_period("M").astype(str)
        pm = dm.groupby("YM", as_index=False).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).tail(24)
        pm["M_MA6"] = pm["Close"].rolling(6).mean()
        pm["M_BIAS"] = (pm["Close"] - pm["M_MA6"]) / (pm["M_MA6"] + 1e-6) * 100
        fig.add_trace(go.Candlestick(x=pm["YM"], open=pm["Open"], high=pm["High"], low=pm["Low"], close=pm["Close"], name="月K線", increasing_line_color="red", decreasing_line_color="green"), row=1, col=1)
        fig.add_trace(go.Bar(x=pm["YM"], y=pm["M_BIAS"], name="半年線乖離(%)", marker_color="#AB47BC"), row=2, col=1)
    else:
        pdf = dd.tail(80)
        fig.add_trace(go.Candlestick(x=pdf["Date"], open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], name="日K線", increasing_line_color="red", decreasing_line_color="green"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["Date"], y=pdf["MA5"], line=dict(color="orange", width=1.2), name="5日線"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["Date"], y=pdf["MA20"], line=dict(color="blue", width=1.5), name="月線(20MA)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=pdf["Date"], y=pdf["BIAS5"], line=dict(color="orange", width=1.2), name="5日乖離(%)"), row=2, col=1)
        fig.add_trace(go.Scatter(x=pdf["Date"], y=pdf["BIAS20"], line=dict(color="#29B6F6", width=1.5), name="20日乖離(%)"), row=2, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=2, col=1)

    fig.update_layout(
        height=460, margin=dict(t=25, b=70, l=10, r=10), xaxis_rangeslider_visible=False,
        dragmode="pan", hovermode="x",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5)
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1, spikecolor="#888")
    fig.update_yaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor="#888")
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": False})

df_daily = get_daily_data(stock_id)
if df_daily is None:
    st.error(f"找不到代號 `{stock_id}` 的資料。")
    st.stop()

df_5m = get_5m_data(stock_id)
df_chips = fetch_twse_official_chips(stock_id)
df_div = fetch_twse_dividends(stock_id)

# 整合證交所與 Yahoo 備援公司基本資料
yf_prof = get_yf_profile(stock_id)
meta = ALL_STOCK_META.get(stock_id, {
    "code": stock_id,
    "name": get_stock_name(stock_id),
    "full_name": yf_prof.get("full_name") or f"{get_stock_name(stock_id)}股份有限公司",
    "market": yf_prof.get("market", "台灣上市/上櫃"),
    "industry": yf_prof.get("industry", "台股產業"),
    "chairman": "-",
    "capital": yf_prof.get("capital", "-"),
    "biz": yf_prof.get("biz", "詳見台灣證交所公開資訊觀測站"),
})
tree_data = get_chain(stock_id, meta["industry"])

@st.cache_data(ttl=900)
def fetch_stock_direct_news(ticker_id, stock_name):
    """直接抓取 Yahoo 奇摩股市個股官方 RSS，提供免轉址直達新聞連結"""
    items = []
    for sfx in (".TW", ".TWO"):
        try:
            url = f"https://yahoo.com{ticker_id}{sfx}"
            root = ET.fromstring(requests.get(url, headers=BROWSER_HEADERS, timeout=6).content)
            for it in root.findall(".//item"):
                raw_t = it.find("pubDate").text if it.find("pubDate") is not None else ""
                try:
                    dt = parsedate_to_datetime(raw_t).astimezone(TZ_TW)
                    ts, tf = dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")
                except Exception:
                    ts, tf = 0, raw_t
                items.append({
                    "title": it.find("title").text,
                    "link": it.find("link").text,
                    "source": "Yahoo奇摩股市",
                    "time": tf,
                    "ts": ts,
                })
            if items:
                break
        except Exception:
            continue
    items.sort(key=lambda x: x["ts"], reverse=True)
    return items[:10]

@st.cache_data(ttl=900)
def fetch_industry_top8_news(kw_str):
    """優先串接鉅亨網(Anue)結構化關鍵字新聞API，並結合台灣前8大財經媒體檢索"""
    items = []
    first_kw = kw_str.split()[0] if kw_str else "台股"
    try:
        api_url = f"https://cnyes.com{urllib.parse.quote(first_kw)}&limit=10"
        res = requests.get(api_url, headers=BROWSER_HEADERS, timeout=6).json()
        for row in res.get("items", {}).get("data", []):
            ts = row.get("publishAt", 0)
            tf = datetime.datetime.fromtimestamp(ts, TZ_TW).strftime("%Y-%m-%d %H:%M") if ts else ""
            nid = row.get("newsId")
            items.append({
                "title": row.get("title", ""),
                "link": f"https://cnyes.com{nid}",
                "source": "鉅亨網 Anue",
                "time": tf,
                "ts": ts,
            })
    except Exception:
        pass
    if len(items) < 5:
        top8 = "(site:ctee.com.tw OR site:https://udn.com OR site:cnyes.com OR site:wealth.com.tw OR site:businessweekly.com.tw OR site:cw.com.tw OR site:technews.tw OR site:bnext.com.tw)"
        items.extend(parse_rss_custom(f"{kw_str} {top8}", limit=8))
    items.sort(key=lambda x: x["ts"], reverse=True)
    return items[:10]

twse_news = fetch_stock_direct_news(stock_id, meta["name"])
ind_news = fetch_industry_top8_news(tree_data["kw"])

all_codes = list(dict.fromkeys([stock_id] + cur_wl + [x["code"] for g in ("up", "mid", "down") for x in tree_data[g]]))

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

    ip, ibt, oratio, vbias, day_vwap_val, day_df, last_day, dd, dp, dbt = compute_all_predictions(rt, ticks, df_5m, df_daily)
    lat_d = dd.iloc[-1]
    f_val, t_val, m_val = int(df_chips["外資(張)"].iloc[0]), int(df_chips["投信(張)"].iloc[0]), int(df_chips["融資增減(張)"].iloc[0])

    tw_now_str = now_tw().strftime("%Y-%m-%d %H:%M:%S")
    mkt_time = f"{rt['date']} {rt['time']}" if (rt and rt["time"] != "--:--:--") else f"休市/盤後（台灣時間 {tw_now_str}）"
    cp = rt["close"] if rt else lat_d["Close"]
    chg = rt["chg"] if rt else (cp - dd["Close"].iloc[-2])
    pct = rt["pct"] if rt else (chg / dd["Close"].iloc[-2] * 100)

    st.markdown(f"### 📌 {disp_name} ({stock_id}) ｜ `{tree_data['name']}` ｜ {mkt_time}")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("證交所即時價", f"{cp:.2f}", f"{chg:+.2f} ({pct:+.2f}%)")
    k2.metric("當日累積量", f"{(rt['vol_lots'] if rt else int(lat_d['Volume']/1000)):,} 張")
    k3.metric(f"⚡ {intraday_win}上漲機率", f"{ip}%", f"分時勝率 {ibt['win_rate']}%")
    k4.metric(f"📈 未來 {daily_days} 日波段機率", f"{dp}%", f"日線勝率 {dbt['win_rate']}%")
    k5.metric(f"外資/投信({df_chips['資料日期'].iloc[0]})", f"{f_val:+,} / {t_val:+,}張", f"融資 {m_val:+,}張")

    with st.expander("🤖 AI 計算預測走勢原因深度解析", expanded=True):
        st.write(f"- **均價乖離與短線動能**：現價 `{cp:.2f}` vs 當日均價線 `{day_vwap_val:.2f}`（乖離 `{vbias*100:+.2f}%`），主動外盤佔比 **{oratio*100:.0f}%**。")
        st.write(f"- **均線結構與法人同步**：月線 `{lat_d['MA20']:.2f}` 元，最新交易日外資 `{f_val:+,} 張`、投信 `{t_val:+,} 張`、融資 `{m_val:+,} 張`。")

    render_mobile_friendly_charts(disp_name, rt, day_df, last_day, dd)

    cb, ct = st.columns(2)
    with cb:
        st.markdown("#### 📋 最佳五檔委買賣")
        if rt and (rt["bp"] or rt["ap"]):
            bp, bv, ap, av = rt["bp"] + [None]*5, rt["bv"] + [None]*5, rt["ap"] + [None]*5, rt["av"] + [None]*5
            st.dataframe(pd.DataFrame([{"買量": bv[i] or "-", "委買": f"{bp[i]:.2f}" if bp[i] else "-", "委賣": f"{ap[i]:.2f}" if ap[i] else "-", "賣量": av[i] or "-"} for i in range(5)]), hide_index=True, use_container_width=True)
        else:
            st.info("非交易時段或暫無五檔")
    with ct:
        st.markdown("#### ⏱️ 盤中即時成交明細")
        if ticks:
            st.dataframe(pd.DataFrame(ticks)[["時間", "成交價", "單量(張)", "盤別", "總量(張)"]], hide_index=True, use_container_width=True, height=215)
        else:
            st.info("休市期間或等待撮合...")

live_cockpit()
st.divider()

t_news, t_chips, t_intro, t_div = st.tabs(["📰 證交所公告 & 前8大財經新聞", "🏦 三大法人與融資融券同步明細", "🏢 個股基本資料簡介", "💰 歷年股利分派紀錄"])
with t_news:
    cn1, cn2 = st.columns(2)
    with cn1:
        st.markdown(f"#### 🏛️ 台灣證交所公告與個股重訊：{meta['name']} ({stock_id})")
        st.markdown(f"🔗 [前往台灣證交所公開資訊觀測站（即時重大訊息）](https://twse.com.tw) ｜ [Yahoo 股市 {stock_id} 個股新聞](https://yahoo.com{stock_id}.TW/news)")
        for n in twse_news:
            st.markdown(f"- 🕒 `{n['time']}` [{n['title']}]({n['link']}) ({n['source']})")
    with cn2:
        st.markdown(f"#### 📰 台灣前 8 大財經媒體產業新聞（關鍵字：{tree_data['kw']}）")
        for n in ind_news:
            st.markdown(f"- 🕒 `{n['time']}` [{n['title']}]({n['link']}) (**{n['source']}**)")
with t_chips:
    st.markdown(f"#### 🏦 {meta['name']} ({stock_id}) 同步籌碼表（與頂部指標 100% 同步）")
    st.dataframe(df_chips, hide_index=True, use_container_width=True)
with t_intro:
    st.markdown(f"### 🏢 {meta['full_name'] or meta['name']} (`{stock_id}`)")
    st.write(f"- **公司簡稱**：{meta['name']} ｜ **掛牌市場別**：{meta['market']} ｜ **所屬產業**：{meta['industry']}")
    st.write(f"- **董事長**：{meta.get('chairman', '-')} ｜ **總經理**：{meta.get('ceo', '-')} ｜ **實收資本額**：{meta.get('capital', '-')}")
    st.info(f"**主要經營業務**：{meta['biz']}")

with t_div:
    st.markdown(f"#### 💰 {meta['name']} ({stock_id}) 歷年除息與股利分派紀錄")
    if not df_div.empty:
        st.dataframe(df_div, hide_index=True, use_container_width=True)
    else:
        st.info("查無近期公開股利資料。")
