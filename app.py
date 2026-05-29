import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import akshare as ak
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import warnings
import ta
from streamlit_autorefresh import st_autorefresh
import time
import os
import base64
from io import BytesIO
from PIL import Image

# 深度学习可选
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, SimpleRNN, Dense
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# OCR可选
try:
    import pytesseract
    import cv2
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

warnings.filterwarnings("ignore")
st.set_page_config(page_title="智能股基预测Pro Max", page_icon="📈", layout="wide")
st.title("📈 智能股基联动预测工具 Pro Max")

# ================= 侧边栏：自定义参数 =================
with st.sidebar.expander("⚙️ 自定义参数", expanded=False):
    predict_days = st.slider("预测天数", 5, 30, 15, step=5)
    ma_short = st.number_input("短期均线", 5)
    ma_mid = st.number_input("中期均线", 10)
    ma_long = st.number_input("长期均线", 20)
    ma_extra = st.number_input("超长期均线", 60)
    rsi_overbought = st.slider("RSI超买", 60, 90, 70)
    rsi_oversold = st.slider("RSI超卖", 10, 40, 30)
    bb_std = st.slider("布林带倍数", 1.0, 3.0, 2.0)
    weight_ma = st.slider("均线权重", 0, 40, 20)
    weight_macd = st.slider("MACD权重", 0, 30, 15)
    weight_rsi = st.slider("RSI权重", 0, 20, 10)
    weight_bb = st.slider("布林带权重", 0, 20, 10)

# ================= 全局数据缓存 =================
@st.cache_data(ttl=300)
def get_stock_info(code):
    try:
        info = ak.stock_individual_info_em(symbol=code)
        return info.set_index("item")["value"].to_dict()
    except: return {}

@st.cache_data(ttl=300)
def get_stock_hist(code, period="daily"):
    try:
        df = ak.stock_zh_a_hist(symbol=code, period=period, adjust="qfq")
        df["日期"] = pd.to_datetime(df["日期"])
        df.sort_values("日期", inplace=True)
        return df
    except: return None

@st.cache_data(ttl=120)
def get_board_list():
    try:
        df = ak.stock_board_industry_name_em()
        df = df[["板块名称","最新价","涨跌幅","换手率","上涨家数","下跌家数","主力净流入"]]
        df["涨跌幅"] = pd.to_numeric(df["涨跌幅"], errors="coerce")
        return df
    except: return None

@st.cache_data(ttl=600)
def get_board_hist(board_name):
    try:
        df = ak.stock_board_industry_hist_em(symbol=board_name, period="日k")
        df["日期"] = pd.to_datetime(df["日期"])
        df.sort_values("日期", inplace=True)
        return df
    except: return None

@st.cache_data(ttl=600)
def get_fund_nav(code):
    try:
        df = ak.fund_open_fund_info_em(symbol=code, indicator="单位净值走势")
        df.columns = ["净值日期","单位净值","日增长率"]
        df["日期"] = pd.to_datetime(df["净值日期"])
        df["收盘"] = pd.to_numeric(df["单位净值"], errors="coerce")
        df["涨跌幅"] = pd.to_numeric(df["日增长率"], errors="coerce")
        df.sort_values("日期", inplace=True)
        return df
    except: return None

@st.cache_data(ttl=30)
def get_realtime_spot():
    try:
        return ak.stock_zh_a_spot_em()[["代码","名称","最新价","涨跌幅"]]
    except: return None

# 板块->基金列表映射（部分示例）
BOARD_FUNDS = {
    "白酒": [("161725","招商中证白酒"),("012414","鹏华中证白酒")],
    "新能源车": [("501057","汇添富新能源汽车"),("515030","华夏中证新能源汽车")],
    "半导体": [("008281","国泰CES半导体"),("512480","国联安半导体")],
    "证券": [("502010","易方达证券"),("512880","国泰中证证券")],
    "军工": [("001475","易方达军工"),("512660","国泰中证军工")],
    "医药制造": [("001551","天弘医药100"),("512010","易方达医药")],
    "食品饮料": [("001632","天弘食品饮料"),("515170","华夏食品饮料")],
    "银行": [("001595","天弘银行"),("512800","华宝银行")],
    "煤炭": [("161724","招商煤炭"),("515220","国泰煤炭")],
    "光伏": [("011103","天弘光伏"),("515790","华泰光伏")],
}

def get_funds_for_board(board_name):
    for k, v in BOARD_FUNDS.items():
        if k in board_name:
            return v
    return []

# ================= 指标计算 =================
def add_indicators(df):
    close = df["收盘"]
    df["MA_SHORT"] = close.rolling(ma_short).mean()
    df["MA_MID"] = close.rolling(ma_mid).mean()
    df["MA_LONG"] = close.rolling(ma_long).mean()
    df["MA_EXTRA"] = close.rolling(ma_extra).mean()
    df["BB_MID"] = close.rolling(ma_long).mean()
    df["BB_UPPER"] = df["BB_MID"] + bb_std * close.rolling(ma_long).std()
    df["BB_LOWER"] = df["BB_MID"] - bb_std * close.rolling(ma_long).std()
    macd = ta.trend.MACD(close)
    df["DIF"] = macd.macd_diff()
    df["DEA"] = macd.macd_signal()
    df["MACD"] = macd.macd()
    df["RSI"] = ta.momentum.RSIIndicator(close).rsi()
    if "最高" in df.columns and "最低" in df.columns:
        high, low = df["最高"], df["最低"]
        kdj = ta.momentum.StochasticOscillator(high, low, close)
        df["K"] = kdj.stoch()
        df["D"] = kdj.stoch_signal()
        df["J"] = 3*df["K"] - 2*df["D"]
    else:
        for c in ["K","D","J"]: df[c] = np.nan
    if "成交量" in df.columns:
        df["OBV"] = ta.volume.OnBalanceVolumeIndicator(close, df["成交量"]).on_balance_volume()
    return df

def trend_score(df):
    latest = df.iloc[-1]
    s = 0
    if latest["MA_SHORT"] > latest["MA_MID"] > latest["MA_LONG"]: s += weight_ma
    elif latest["MA_SHORT"] < latest["MA_MID"] < latest["MA_LONG"]: s -= weight_ma
    if latest["DIF"] > latest["DEA"] and latest["MACD"] > 0: s += weight_macd
    elif latest["DIF"] < latest["DEA"] and latest["MACD"] < 0: s -= weight_macd
    rsi = latest["RSI"]
    if rsi > rsi_overbought: s -= weight_rsi
    elif rsi < rsi_oversold: s += weight_rsi
    if latest["收盘"] > latest["BB_UPPER"]: s -= weight_bb
    elif latest["收盘"] < latest["BB_LOWER"]: s += weight_bb
    return max(-100, min(100, s))

def trend_grade(s): 
    if s>=40: return "🟢强烈看多"
    if s>=20: return "🟢偏多"
    if s>-20: return "🟡震荡"
    if s>-40: return "🔴偏空"
    return "🔴强烈看空"

def advice_text(score, pred_dir):
    if score>=40 and pred_dir=="up": return "🔥强烈加仓"
    if score>=20 and pred_dir=="up": return "✅建议加仓"
    if score>=20 and pred_dir=="down": return "⏸️持有不动"
    if score>-20:
        return "📈持有" if pred_dir=="up" else "🤚观望"
    if score>-40: return "⚠️减仓"
    return "🚨清仓"

# ================= 预测模型 =================
def linear_predict(df, days):
    train = df[["收盘"]].iloc[-60:].copy()
    train["t"] = np.arange(len(train)).reshape(-1,1)
    X,y = train[["t"]], train["收盘"]
    m = LinearRegression().fit(X,y)
    last = len(train)-1
    preds = m.predict(np.arange(last+1, last+1+days).reshape(-1,1))
    resid = y - m.predict(X)
    std = np.std(resid)
    lower, upper = preds-1.96*std, preds+1.96*std
    dir_ = "up" if preds[-1] > y.iloc[-1] else "down"
    return preds, lower, upper, dir_

def create_rnn_model(look_back=30, rnn_type="LSTM"):
    model = Sequential()
    if rnn_type == "LSTM":
        layer = LSTM
    elif rnn_type == "GRU":
        layer = GRU
    else:
        layer = SimpleRNN
    model.add(layer(50, return_sequences=True, input_shape=(look_back,1)))
    model.add(layer(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def rnn_predict(df, days, rnn_type="LSTM"):
    if not TF_AVAILABLE:
        st.error("TensorFlow未安装")
        return linear_predict(df, days)
    close = df["收盘"].values.reshape(-1,1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close)
    look_back = 30
    x_tr, y_tr = [], []
    for i in range(look_back, len(scaled)):
        x_tr.append(scaled[i-look_back:i,0])
        y_tr.append(scaled[i,0])
    x_tr, y_tr = np.array(x_tr), np.array(y_tr)
    x_tr = x_tr.reshape(x_tr.shape[0], x_tr.shape[1], 1)
    model = create_rnn_model(look_back, rnn_type)
    model.fit(x_tr, y_tr, epochs=20, batch_size=32, verbose=0)
    last_window = scaled[-look_back:].reshape(1,look_back,1)
    future_scaled = []
    for _ in range(days):
        pred = model.predict(last_window, verbose=0)[0,0]
        future_scaled.append(pred)
        last_window = np.append(last_window[:,1:,:], [[[pred]]], axis=1)
    preds = scaler.inverse_transform(np.array(future_scaled).reshape(-1,1)).flatten()
    y_pred_tr = model.predict(x_tr, verbose=0).flatten()
    std = np.std(y_tr - y_pred_tr)
    lower, upper = preds-1.96*std, preds+1.96*std
    dir_ = "up" if preds[-1] > close[-1] else "down"
    return preds, lower, upper, dir_

def predict_future(df, method="linear", days=None):
    if days is None: days = predict_days
    if method == "linear":
        return linear_predict(df, days)
    else:
        return rnn_predict(df, days, method)

# ================= 可视化 =================
def plot_candlestick(df, period="日K", show_signals=True):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7,0.3])
    if "开盘" in df.columns:
        fig.add_trace(go.Candlestick(x=df["日期"], open=df["开盘"], high=df["最高"],
                                     low=df["最低"], close=df["收盘"], name="K线"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df["日期"], y=df["收盘"], mode="lines", name="净值"), row=1, col=1)
    for ma in ["MA_SHORT","MA_MID","MA_LONG","MA_EXTRA"]:
        fig.add_trace(go.Scatter(x=df["日期"], y=df[ma], mode="lines", line=dict(width=1), name=ma.replace("MA_","MA")), row=1, col=1)
    if "BB_UPPER" in df.columns:
        fig.add_trace(go.Scatter(x=df["日期"], y=df["BB_UPPER"], line=dict(color="gray",dash="dash"), name="上轨"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df["日期"], y=df["BB_LOWER"], line=dict(color="gray",dash="dash"), name="下轨"), row=1, col=1)
    if "成交量" in df.columns:
        colors = ["red" if row["收盘"]>=row["开盘"] else "green" for _, row in df.iterrows()]
        fig.add_trace(go.Bar(x=df["日期"], y=df["成交量"], marker_color=colors, name="量"), row=2, col=1)
    else:
        fig.add_trace(go.Scatter(x=df["日期"], y=df["涨跌幅"], mode="lines", name="涨幅%"), row=2, col=1)
    if show_signals:
        buy_signals, sell_signals = find_signals(df)
        if buy_signals:
            dates_b, prices_b, texts_b = zip(*buy_signals)
            fig.add_trace(go.Scatter(x=dates_b, y=prices_b, mode="markers", marker=dict(symbol="triangle-up",size=12,color="red"),
                                     name="买", text=texts_b, hoverinfo="text+x+y"), row=1, col=1)
        if sell_signals:
            dates_s, prices_s, texts_s = zip(*sell_signals)
            fig.add_trace(go.Scatter(x=dates_s, y=prices_s, mode="markers", marker=dict(symbol="triangle-down",size=12,color="green"),
                                     name="卖", text=texts_s, hoverinfo="text+x+y"), row=1, col=1)
    fig.update_layout(title=f"{period}图", xaxis_rangeslider_visible=False, height=600)
    return fig

def find_signals(df):
    buy, sell = [], []
    for i in range(1, len(df)):
        if df["DIF"].iloc[i] > df["DEA"].iloc[i] and df["DIF"].iloc[i-1] <= df["DEA"].iloc[i-1]:
            buy.append((df["日期"].iloc[i], df["收盘"].iloc[i], "MACD金叉"))
        if df["DIF"].iloc[i] < df["DEA"].iloc[i] and df["DIF"].iloc[i-1] >= df["DEA"].iloc[i-1]:
            sell.append((df["日期"].iloc[i], df["收盘"].iloc[i], "MACD死叉"))
        if "K" in df.columns and not pd.isna(df["K"].iloc[i]):
            if df["K"].iloc[i] > df["D"].iloc[i] and df["K"].iloc[i-1] <= df["D"].iloc[i-1]:
                buy.append((df["日期"].iloc[i], df["收盘"].iloc[i], "KDJ金叉"))
            if df["K"].iloc[i] < df["D"].iloc[i] and df["K"].iloc[i-1] >= df["D"].iloc[i-1]:
                sell.append((df["日期"].iloc[i], df["收盘"].iloc[i], "KDJ死叉"))
    return buy, sell

def plot_prediction(hist, preds, lower, upper, title="预测"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["日期"], y=hist["收盘"], mode="lines", name="历史"))
    future_dates = pd.date_range(hist["日期"].iloc[-1]+timedelta(days=1), periods=len(preds), freq="B")
    fig.add_trace(go.Scatter(x=future_dates, y=preds, mode="lines+markers", name="预测", line=dict(dash="dash", color="red")))
    fig.add_trace(go.Scatter(x=future_dates, y=upper, mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=future_dates, y=lower, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(255,0,0,0.15)", name="置信"))
    fig.update_layout(title=title, hovermode="x unified")
    return fig

def plot_indicators(df):
    rows = ["MACD"]
    if "K" in df.columns and not df["K"].isna().all(): rows.append("KDJ")
    rows.append("RSI")
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.02, subplot_titles=rows)
    r=1
    fig.add_trace(go.Scatter(x=df["日期"], y=df["DIF"], name="DIF"), row=r, col=1)
    fig.add_trace(go.Scatter(x=df["日期"], y=df["DEA"], name="DEA"), row=r, col=1)
    fig.add_trace(go.Bar(x=df["日期"], y=df["MACD"], marker_color=np.where(df["MACD"]>0,"red","green"), name="MACD柱"), row=r, col=1)
    r+=1
    if "K" in df.columns and not df["K"].isna().all():
        fig.add_trace(go.Scatter(x=df["日期"], y=df["K"], name="K"), row=r, col=1)
        fig.add_trace(go.Scatter(x=df["日期"], y=df["D"], name="D"), row=r, col=1)
        fig.add_trace(go.Scatter(x=df["日期"], y=df["J"], name="J"), row=r, col=1)
        r+=1
    fig.add_trace(go.Scatter(x=df["日期"], y=df["RSI"], name="RSI"), row=r, col=1)
    fig.add_hline(y=rsi_overbought, line_dash="dash", line_color="gray", row=r, col=1)
    fig.add_hline(y=rsi_oversold, line_dash="dash", line_color="gray", row=r, col=1)
    fig.update_layout(height=200+150*len(rows), hovermode="x unified")
    return fig

# ================= 持仓管理 =================
def init_portfolio():
    if "stock_portfolio" not in st.session_state:
        st.session_state.stock_portfolio = []  # [{code, name, quantity, avg_cost, trades: [{date, type, price, qty}]}]
    if "fund_portfolio" not in st.session_state:
        st.session_state.fund_portfolio = []

def add_stock_trade(code, name, qty, price, trade_type, date=None):
    for s in st.session_state.stock_portfolio:
        if s["code"] == code:
            s["trades"].append({"date": date or datetime.now().strftime("%Y-%m-%d"),
                                "type": trade_type, "price": price, "qty": qty})
            # 更新总数量和平均成本
            total_qty = sum(t["qty"] if t["type"]=="buy" else -t["qty"] for t in s["trades"])
            total_cost = sum(t["price"]*t["qty"] for t in s["trades"] if t["type"]=="buy")
            s["quantity"] = total_qty
            s["avg_cost"] = total_cost / total_qty if total_qty > 0 else 0
            return
    # 新股票
    st.session_state.stock_portfolio.append({
        "code": code, "name": name, "quantity": qty if trade_type=="buy" else -qty,
        "avg_cost": price if trade_type=="buy" else 0,
        "trades": [{"date": date or datetime.now().strftime("%Y-%m-%d"), "type": trade_type, "price": price, "qty": qty}]
    })

def add_fund_trade(code, name, amount, nav, trade_type, date=None):
    qty = amount / nav
    for f in st.session_state.fund_portfolio:
        if f["code"] == code:
            f["trades"].append({"date": date or datetime.now().strftime("%Y-%m-%d"),
                                "type": trade_type, "nav": nav, "amount": amount, "qty": qty})
            total_qty = sum(t["qty"] if t["type"]=="buy" else -t["qty"] for t in f["trades"])
            total_cost = sum(t["amount"] for t in f["trades"] if t["type"]=="buy")
            f["quantity"] = total_qty
            f["avg_cost_nav"] = total_cost / total_qty if total_qty > 0 else 0
            return
    st.session_state.fund_portfolio.append({
        "code": code, "name": name, "quantity": qty if trade_type=="buy" else -qty,
        "avg_cost_nav": nav if trade_type=="buy" else 0,
        "trades": [{"date": date or datetime.now().strftime("%Y-%m-%d"), "type": trade_type, "nav": nav, "amount": amount, "qty": qty}]
    })

def get_stock_holdings_df():
    data = []
    for s in st.session_state.stock_portfolio:
        if s["quantity"] > 0:
            info = get_stock_info(s["code"])
            price = info.get("最新价", None) if info else None
            if price is None:
                spot = get_realtime_spot()
                if spot is not None:
                    row = spot[spot["代码"]==s["code"]]
                    if len(row)>0: price = row.iloc[0]["最新价"]
            market_val = s["quantity"] * price if price else None
            profit = market_val - s["quantity"]*s["avg_cost"] if market_val else None
            data.append({
                "代码": s["code"], "名称": s["name"], "持有数量": s["quantity"],
                "成本价": f"{s['avg_cost']:.2f}", "现价": f"{price:.2f}" if price else "-",
                "市值": f"{market_val:.2f}" if market_val else "-",
                "盈亏": f"{profit:.2f}" if profit else "-",
                "盈亏%": f"{(profit/(s['quantity']*s['avg_cost']))*100:.2f}%" if profit and s["avg_cost"]>0 else "-"
            })
    return pd.DataFrame(data)

def get_fund_holdings_df():
    data = []
    for f in st.session_state.fund_portfolio:
        if f["quantity"] > 0:
            nav_df = get_fund_nav(f["code"])
            if nav_df is not None and len(nav_df)>0:
                last_nav = nav_df.iloc[-1]["收盘"]
                market_val = f["quantity"] * last_nav
                cost = f["quantity"] * f["avg_cost_nav"]
                profit = market_val - cost
                data.append({
                    "代码": f["code"], "名称": f["name"], "持有份额": f"{f['quantity']:.2f}",
                    "成本净值": f"{f['avg_cost_nav']:.4f}",
                    "最新净值": f"{last_nav:.4f}",
                    "市值": f"{market_val:.2f}",
                    "盈亏": f"{profit:.2f}",
                    "盈亏%": f"{(profit/cost)*100:.2f}%" if cost>0 else "-"
                })
    return pd.DataFrame(data)

# ================= OCR 识别 =================
def ocr_holdings(image_file):
    if not OCR_AVAILABLE:
        st.error("OCR库未安装，请使用文本导入")
        return None
    try:
        image = Image.open(image_file)
        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        text = pytesseract.image_to_string(gray, lang='chi_sim')
        st.text_area("识别结果（可编辑）", text, height=200)
        # 简单解析：每行找代码和数量，格式：代码 名称 数量
        lines = text.strip().split('\n')
        trades = []
        for line in lines:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                code = parts[0]
                try:
                    qty = float(parts[-1])
                except:
                    qty = 100
                trades.append((code, qty))
        return trades
    except Exception as e:
        st.error(f"OCR识别失败: {e}")
        return None

# ================= 组合回测 =================
def portfolio_backtest(holdings_df, start_date=None, end_date=None):
    if holdings_df.empty: return None
    codes = holdings_df["代码"].tolist()
    weights = holdings_df["持有数量"].values / holdings_df["持有数量"].sum()
    # 获取所有股票的历史数据
    price_df = pd.DataFrame()
    for code in codes:
        hist = get_stock_hist(code)
        if hist is not None:
            hist = hist[["日期","收盘"]].set_index("日期")
            hist.columns = [code]
            price_df = pd.concat([price_df, hist], axis=1)
    price_df = price_df.sort_index().ffill().dropna()
    if start_date:
        price_df = price_df[price_df.index >= start_date]
    if end_date:
        price_df = price_df[price_df.index <= end_date]
    rets = price_df.pct_change().dropna()
    port_ret = (rets * weights).sum(axis=1)
    cumulative = (1+port_ret).cumprod()
    max_dd = (cumulative / cumulative.cummax() - 1).min()
    sharpe = port_ret.mean() / port_ret.std() * np.sqrt(252)
    return cumulative, max_dd, sharpe

# ================= 页面：股票预测 =================
def stock_page():
    st.header("🔍 个股分析")
    code = st.text_input("股票代码", "600519")
    period = st.radio("周期", ["日K","周K","月K"], horizontal=True)
    period_map = {"日K":"daily","周K":"weekly","月K":"monthly"}
    model_choice = st.radio("预测模型", ["线性回归","LSTM","GRU","SimpleRNN"], horizontal=True)
    if st.button("分析"):
        with st.spinner("加载中..."):
            info = get_stock_info(code)
            if info:
                cols = st.columns(3)
                cols[0].metric("名称", info.get("股票简称","?"))
                cols[1].metric("行业", info.get("行业","?"))
                cols[2].metric("市盈率", info.get("市盈率-动态","?"))
            hist = get_stock_hist(code, period_map[period])
            if hist is None or len(hist)<60: st.warning("数据不足"); return
            hist = add_indicators(hist)
            score = trend_score(hist)
            grade = trend_grade(score)
            col1,col2,col3 = st.columns(3)
            col1.metric("评分", score, grade)
            col2.metric("现价", f"{hist['收盘'].iloc[-1]:.2f}")
            col3.metric("涨跌", f"{hist['涨跌幅'].iloc[-1]:.2f}%")
            st.progress((score+100)/200)

            tab1,tab2,tab3,tab4 = st.tabs(["K线图","指标","预测","数据"])
            with tab1:
                st.plotly_chart(plot_candlestick(hist, period), use_container_width=True)
            with tab2:
                st.plotly_chart(plot_indicators(hist), use_container_width=True)
            with tab3:
                method = "linear" if model_choice=="线性回归" else model_choice
                preds, lower, upper, dir_ = predict_future(hist, method)
                adv = advice_text(score, dir_)
                st.plotly_chart(plot_prediction(hist, preds, lower, upper), use_container_width=True)
                st.markdown(f"### {adv}")
                st.info(f"依据：{generate_reason(hist, dir_, score)}")
            with tab4:
                st.dataframe(hist.tail(30).style.format({"涨跌幅":"{:.2f}%"}), use_container_width=True)
                csv = hist.to_csv(index=False).encode()
                st.download_button("下载CSV", csv, f"{code}.csv")

def generate_reason(df, dir_, score):
    latest = df.iloc[-1]
    parts = []
    if latest["MA_SHORT"] > latest["MA_MID"] > latest["MA_LONG"]: parts.append("均线多头")
    else: parts.append("均线交织/空头")
    if latest["DIF"] > latest["DEA"]: parts.append("MACD金叉")
    else: parts.append("MACD死叉")
    rsi = latest["RSI"]
    if rsi > rsi_overbought: parts.append(f"RSI超买({rsi:.1f})")
    elif rsi < rsi_oversold: parts.append(f"RSI超卖({rsi:.1f})")
    if latest["收盘"] > latest["BB_UPPER"]: parts.append("突破上轨")
    elif latest["收盘"] < latest["BB_LOWER"]: parts.append("跌破下轨")
    return "；".join(parts)

# ================= 板块穿透（新） =================
def board_page():
    st.header("🏭 板块穿透")
    boards = get_board_list()
    if boards is None: st.error("获取失败"); return
    boards["养基宝"] = boards["板块名称"].apply(lambda x: next((k for k,v in YANGJIBAO_MAP.items() if any(k2 in x for k2 in v)), "其他"))
    cat = st.selectbox("筛选板块", ["全部"]+sorted(boards["养基宝"].unique()))
    disp = boards if cat=="全部" else boards[boards["养基宝"]==cat]
    st.dataframe(disp.style.format({"涨跌幅":"{:.2f}%"}), height=400)

    st.subheader("🔮 板块预测")
    sel_label = st.selectbox("选择行业", [f"[{row['养基宝']}] {row['板块名称']}" for _,row in boards.iterrows()])
    sel_name = sel_label.split("] ")[-1]
    model_choice = st.radio("预测模型", ["线性回归","LSTM"], key="board_model")
    if st.button("预测板块"):
        hist = get_board_hist(sel_name)
        if hist is not None and len(hist)>60:
            hist = add_indicators(hist)
            score = trend_score(hist)
            preds, lower, upper, dir_ = predict_future(hist, model_choice if model_choice!="线性回归" else "linear")
            adv = advice_text(score, dir_)
            grade = trend_grade(score)
            col1,col2,col3 = st.columns(3)
            col1.metric("评分", score, grade)
            col2.metric("指数", f"{hist['收盘'].iloc[-1]:.2f}")
            col3.metric("涨跌", f"{hist['涨跌幅'].iloc[-1]:.2f}%")
            st.progress((score+100)/200)
            tab1,tab2 = st.tabs(["预测","指标"])
            with tab1:
                st.plotly_chart(plot_prediction(hist, preds, lower, upper), use_container_width=True)
                st.markdown(f"### {adv}")
                st.info(generate_reason(hist, dir_, score))
            with tab2:
                st.plotly_chart(plot_indicators(hist), use_container_width=True)

            # 显示板块关联基金
            funds = get_funds_for_board(sel_name)
            if funds:
                with st.expander(f"📦 {sel_name} 关联基金"):
                    fund_data = []
                    for fcode, fname in funds:
                        nav = get_fund_nav(fcode)
                        if nav is not None and len(nav)>0:
                            last = nav.iloc[-1]
                            w1 = (nav["收盘"].iloc[-5] / nav["收盘"].iloc[-10] - 1) * 100
                            m1 = (nav["收盘"].iloc[-1] / nav["收盘"].iloc[-22] - 1) * 100 if len(nav)>=22 else None
                            fund_data.append({
                                "代码": fcode, "名称": fname,
                                "昨日涨跌": f"{last['涨跌幅']:.2f}%",
                                "近一周": f"{w1:.2f}%" if w1 else "-",
                                "近一月": f"{m1:.2f}%" if m1 else "-"
                            })
                    st.dataframe(pd.DataFrame(fund_data))
            else:
                st.info("暂无关联基金")

# 养基宝映射
YANGJIBAO_MAP = {
    "消费":["白酒","食品饮料","家电","旅游","农业"],
    "医药":["医药制造","医疗器械","中药"],
    "科技":["半导体","计算机","通信","芯片"],
    "新能源":["新能源车","光伏","风电","锂电池"],
    "金融":["证券","银行","保险"],
    "周期":["煤炭","钢铁","有色金属","化工"],
    "军工":["军工","航天航空"],
}

# ================= 持仓管理页面 =================
def portfolio_page():
    init_portfolio()
    tab = st.radio("持仓类型", ["股票持仓", "基金持仓", "组合回测"], horizontal=True)

    if tab == "股票持仓":
        st.subheader("📊 股票持仓")
        col1, col2 = st.columns(2)
        with col1:
            with st.form("add_stock"):
                code = st.text_input("代码")
                name = st.text_input("名称")
                qty = st.number_input("数量", min_value=1, value=100)
                price = st.number_input("价格", min_value=0.01, value=10.0)
                trade_type = st.selectbox("交易类型", ["buy", "sell"])
                submitted = st.form_submit_button("添加交易")
                if submitted:
                    add_stock_trade(code, name, qty, price, trade_type)
                    st.success("已添加")
        with col2:
            st.subheader("快速导入")
            text_import = st.text_area("粘贴持仓文本（每行：代码 名称 数量 成本价）", height=100)
            if st.button("文本导入"):
                for line in text_import.strip().split('\n'):
                    parts = line.split()
                    if len(parts)>=4:
                        add_stock_trade(parts[0], parts[1], float(parts[2]), float(parts[3]), "buy")
                st.success("导入完成")
            if OCR_AVAILABLE:
                uploaded = st.file_uploader("上传截图", type=["png","jpg","jpeg"])
                if uploaded:
                    trades = ocr_holdings(uploaded)
                    if trades:
                        for code, qty in trades:
                            info = get_stock_info(code)
                            name = info.get("股票简称", code) if info else code
                            add_stock_trade(code, name, qty, 10.0, "buy")  # 默认价格10，需手动修改
                        st.success("OCR导入完成，请检查价格")

        # 显示持仓
        df = get_stock_holdings_df()
        if not df.empty:
            st.dataframe(df, use_container_width=True)
            # 交易节点展示
            st.subheader("交易记录")
            for s in st.session_state.stock_portfolio:
                if s["quantity"] > 0:
                    with st.expander(f"{s['code']} {s['name']} 交易记录"):
                        trades_df = pd.DataFrame(s["trades"])
                        st.dataframe(trades_df)
        else:
            st.info("暂无持仓")

    elif tab == "基金持仓":
        st.subheader("💰 基金持仓")
        col1, col2 = st.columns(2)
        with col1:
            with st.form("add_fund"):
                code = st.text_input("基金代码")
                name = st.text_input("基金名称")
                amount = st.number_input("申购金额", min_value=100.0, value=1000.0)
                nav = st.number_input("买入净值", min_value=0.0001, value=1.0, format="%.4f")
                trade_type = st.selectbox("交易类型", ["buy", "sell"])
                if st.form_submit_button("添加"):
                    add_fund_trade(code, name, amount, nav, trade_type)
                    st.success("已添加")
        with col2:
            st.info("也可在自选基金页面添加后自动同步？暂手动")

        fdf = get_fund_holdings_df()
        if not fdf.empty:
            total_market = sum(float(v) for v in fdf["市值"]) if "市值" in fdf else 0
            total_profit = sum(float(v) for v in fdf["盈亏"]) if "盈亏" in fdf else 0
            st.metric("总市值", f"{total_market:.2f}", f"{total_profit:.2f}")
            st.dataframe(fdf, use_container_width=True)

            # 穿透板块分析
            st.subheader("板块穿透分析")
            # 根据基金代码找到对应板块（粗略）
            for _, row in fdf.iterrows():
                # 查找板块
                board = "未知"
                for bk, funds in BOARD_FUNDS.items():
                    if any(row["代码"] == f[0] for f in funds):
                        board = bk
                        break
                st.write(f"{row['名称']} → {board} 板块 | 盈亏: {row['盈亏']}")

            st.subheader("基金详情（点击展开）")
            for _, row in fdf.iterrows():
                with st.expander(f"{row['代码']} {row['名称']}"):
                    nav = get_fund_nav(row["代码"])
                    if nav is not None and len(nav)>60:
                        nav = add_indicators(nav)
                        tab_f1, tab_f2 = st.tabs(["净值走势","技术指标"])
                        with tab_f1:
                            st.plotly_chart(plot_candlestick(nav, show_signals=False), use_container_width=True)
                        with tab_f2:
                            st.plotly_chart(plot_indicators(nav), use_container_width=True)
                        # 显示近期涨跌
                        last_nav = nav.iloc[-1]
                        w1 = (nav["收盘"].iloc[-5] / nav["收盘"].iloc[-10] - 1)*100
                        m1 = (nav["收盘"].iloc[-1] / nav["收盘"].iloc[-22] - 1)*100 if len(nav)>=22 else None
                        st.metric("近一周", f"{w1:.2f}%")
                        st.metric("近一月", f"{m1:.2f}%" if m1 else "-")
                    else:
                        st.warning("数据不足")
        else:
            st.info("暂无持仓")

    else:  # 组合回测
        st.subheader("📈 股票持仓组合回测")
        df = get_stock_holdings_df()
        if df.empty:
            st.warning("请先添加股票持仓")
        else:
            if st.button("开始回测"):
                cum, maxdd, sharpe = portfolio_backtest(df)
                if cum is not None:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=cum.index, y=cum.values, mode="lines", name="累计净值"))
                    fig.update_layout(title="组合净值曲线", yaxis_title="净值")
                    st.plotly_chart(fig, use_container_width=True)
                    st.metric("最大回撤", f"{maxdd:.2%}")
                    st.metric("夏普比率", f"{sharpe:.2f}")
                else:
                    st.error("数据不足")

# ================= 其他页面 =================
def fund_watchlist_page():
    # 原有的自选基金页面，增加板块关联展示和业绩分析
    st.header("⭐ 自选基金")
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = []
    col1, col2 = st.columns([3,1])
    with col1: code = st.text_input("基金代码")
    with col2:
        if st.button("添加"):
            try:
                info = ak.fund_open_fund_info_em(symbol=code, indicator="基金概况")
                name = info[info["item"]=="基金简称"]["value"].values[0]
                if not any(f["code"]==code for f in st.session_state.watchlist):
                    st.session_state.watchlist.append({"code":code, "name":name})
                    st.success(f"已添加 {name}")
            except: st.error("无效")
    if st.session_state.watchlist:
        for i, f in enumerate(st.session_state.watchlist):
            cols = st.columns([1,2,1,1,1,1])
            nav = get_fund_nav(f["code"])
            if nav is not None and len(nav)>0:
                last = nav.iloc[-1]
                cols[0].write(f["code"]); cols[1].write(f["name"])
                cols[2].write(f"{last['收盘']:.4f}"); cols[3].write(f"{last['涨跌幅']:.2f}%")
                cols[4].write(last["日期"].strftime("%Y-%m-%d"))
            else:
                cols[0].write(f["code"]); cols[1].write(f["name"]); cols[2].write("-"); cols[3].write("-"); cols[4].write("失败")
            if cols[5].button("删除", key=f"del_{i}"):
                st.session_state.watchlist.pop(i); st.rerun()
        sel = st.selectbox("分析", [f"{f['code']} - {f['name']}" for f in st.session_state.watchlist])
        if sel:
            code = sel.split(" - ")[0]
            nav = get_fund_nav(code)
            if nav is not None and len(nav)>60:
                nav = add_indicators(nav)
                score = trend_score(nav)
                preds, lower, upper, dir_ = predict_future(nav, "linear")
                adv = advice_text(score, dir_)
                st.progress((score+100)/200)
                col1,col2,col3 = st.columns(3)
                col1.metric("评分", score, trend_grade(score))
                col2.metric("净值", f"{nav['收盘'].iloc[-1]:.4f}")
                col3.metric("涨跌", f"{nav['涨跌幅'].iloc[-1]:.2f}%")
                tab1,tab2 = st.tabs(["净值预测","指标"])
                with tab1:
                    st.plotly_chart(plot_prediction(nav, preds, lower, upper), use_container_width=True)
                    st.markdown(f"### {adv}")
                with tab2:
                    st.plotly_chart(plot_indicators(nav), use_container_width=True)
            else: st.warning("数据不足")

def market_page():
    st.header("📊 市场情绪与提醒")
    auto = st.sidebar.checkbox("自动刷新(10s)", False)
    if auto:
        st_autorefresh(interval=10000, key="mkt_refresh")
    act = get_market_activity()
    if act:
        cols = st.columns(4)
        cols[0].metric("上证", f"{act.get('上证指数','-'):.2f}")
        cols[1].metric("涨停", act.get("涨停家数","-"))
        cols[2].metric("跌停", act.get("跌停家数","-"))
        cols[3].metric("成交额亿", f"{act.get('成交额(亿)','-'):.0f}")
    st.subheader("🔔 提醒")
    code = st.text_input("监控代码", "600519")
    price_th = st.number_input("价格阈值", 0.0)
    pct_th = st.number_input("涨幅阈值%", 3.0)
    spot = get_realtime_spot()
    if spot is not None and code:
        row = spot[spot["代码"]==code]
        if len(row)>0:
            price = row.iloc[0]["最新价"]
            pct = row.iloc[0]["涨跌幅"]
            st.metric(f"{code}", f"{price:.2f}", f"{pct:.2f}%")
            if price_th>0 and price>=price_th: st.balloons(); st.toast("🚨价格触发")
            if abs(pct)>=pct_th: st.toast(f"🚨涨幅触发 {pct:.2f}%")

@st.cache_data(ttl=300)
def get_market_activity():
    try:
        zt = ak.stock_zt_pool_em(date=datetime.now().strftime("%Y%m%d"))
        dt = ak.stock_zt_pool_dtgc_em(date=datetime.now().strftime("%Y%m%d"))
        sh = ak.stock_zh_index_daily_em(symbol="sh000001")
        last = sh.iloc[-1]
        return {
            "涨停家数": len(zt) if zt is not None else 0,
            "跌停家数": len(dt) if dt is not None else 0,
            "上证指数": last["close"],
            "成交额(亿)": last["amount"]/1e8 if "amount" in last else 0
        }
    except: return {}

# ================= 主路由 =================
pages = {
    "股票预测": stock_page,
    "板块穿透与基金": board_page,
    "自选基金": fund_watchlist_page,
    "持仓管理": portfolio_page,
    "市场情绪": market_page,
}
choice = st.sidebar.radio("导航", list(pages.keys()))
pages[choice]()