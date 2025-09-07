import time
import threading
import os
import logging
import requests
import telebot
import pandas as pd
import numpy as np
from datetime import datetime

# ---- Config from environment ----
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN')
CHAT_ID = os.getenv('CHAT_ID')
SYMBOL = os.getenv('SYMBOL', 'BTCUSDT')
FRAME = os.getenv('FRAME', '5m')   # timeframe used for klines
LOOP_SECONDS = int(os.getenv('LOOP_SECONDS', '30'))  # send every 30 seconds by default
TESTNET = os.getenv('BINANCE_TESTNET', 'false').lower() in ('1', 'true', 'yes')

# Base URL selection (Futures)
BINANCE_BASE = 'https://testnet.binancefuture.com' if TESTNET else 'https://fapi.binance.com'

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

bot = telebot.TeleBot(TELEGRAM_TOKEN, threaded=True)

last_signal = None
started_at = datetime.utcnow()

def fetch_klines(symbol=SYMBOL, interval=FRAME, limit=200):
    url = f"{BINANCE_BASE}/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    data = r.json()
    cols = ['open_time','open','high','low','close','volume','close_time','quote_asset_vol','num_trades','tb_base','tb_quote','ignore']
    df = pd.DataFrame(data, columns=cols)
    df['open'] = df['open'].astype(float)
    df['high'] = df['high'].astype(float)
    df['low'] = df['low'].astype(float)
    df['close'] = df['close'].astype(float)
    df['volume'] = df['volume'].astype(float)
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    return df

def compute_indicators(df):
    df = df.copy()
    # EMAs
    df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    # RSI
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    df['rsi'] = 100 - (100 / (1 + rs))
    df['rsi'].fillna(50, inplace=True)
    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    # Bollinger Bands
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
    # ATR
    df['tr1'] = df['high'] - df['low']
    df['tr2'] = (df['high'] - df['close'].shift()).abs()
    df['tr3'] = (df['low'] - df['close'].shift()).abs()
    df['tr'] = df[['tr1','tr2','tr3']].max(axis=1)
    df['atr'] = df['tr'].rolling(14).mean()
    # VWAP (windowed)
    tp = (df['high'] + df['low'] + df['close']) / 3
    df['vwap'] = (tp * df['volume']).rolling(50).sum() / (df['volume'].rolling(50).sum())
    return df

def generate_signal(df):
    recent = df.iloc[-1]
    score = 0.0
    reasons = []
    # EMA crossover
    if recent['ema20'] > recent['ema50']:
        score += 1.5
        reasons.append('EMA20>EMA50')
    else:
        score -= 1.5
        reasons.append('EMA20<EMA50')
    # MACD histogram
    if recent['macd_hist'] > 0:
        score += 1.0
        reasons.append('MACD+')
    else:
        score -= 1.0
        reasons.append('MACD-')
    # RSI
    if recent['rsi'] < 30:
        score += 0.8
        reasons.append('RSI oversold')
    elif recent['rsi'] > 70:
        score -= 0.8
        reasons.append('RSI overbought')
    # Bollinger proximity
    if recent['close'] > recent['bb_upper']:
        score -= 0.5
        reasons.append('Above BB upper')
    elif recent['close'] < recent['bb_lower']:
        score += 0.5
        reasons.append('Below BB lower')
    # VWAP bias
    if pd.notna(recent['vwap']):
        if recent['close'] > recent['vwap']:
            score += 0.4
            reasons.append('Above VWAP')
        else:
            score -= 0.4
            reasons.append('Below VWAP')
    # ATR (volatility) - no direct score but used for SL/TP
    atr = recent['atr'] if pd.notna(recent['atr']) else np.nan
    # Map score to signal
    signal = 'NEUTRAL'
    if score >= 1.5:
        signal = 'LONG'
    elif score <= -1.5:
        signal = 'SHORT'
    # Confidence (rough)
    confidence = min(95, max(10, int((abs(score) / 4.5) * 100)))
    # SL/TP suggestions using ATR
    if not np.isnan(atr):
        if signal == 'LONG':
            sl = recent['close'] - atr * 1.5
            tp = recent['close'] + atr * 3
        elif signal == 'SHORT':
            sl = recent['close'] + atr * 1.5
            tp = recent['close'] - atr * 3
        else:
            sl = None
            tp = None
    else:
        sl = None
        tp = None
    return {
        'signal': signal,
        'score': round(score, 3),
        'confidence': confidence,
        'price': recent['close'],
        'rsi': round(recent['rsi'],2),
        'macd_hist': round(recent['macd_hist'],6),
        'ema20': round(recent['ema20'],2),
        'ema50': round(recent['ema50'],2),
        'bb_upper': round(recent['bb_upper'],2) if pd.notna(recent['bb_upper']) else None,
        'bb_lower': round(recent['bb_lower'],2) if pd.notna(recent['bb_lower']) else None,
        'vwap': round(recent['vwap'],2) if pd.notna(recent['vwap']) else None,
        'atr': round(atr,2) if not np.isnan(atr) else None,
        'sl': round(sl,2) if sl is not None else None,
        'tp': round(tp,2) if tp is not None else None,
        'reasons': reasons
    }

def format_message(sig):
    lines = [
        f"⏱ {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"📈 زوج: {SYMBOL}",
        f"🔔 إشارة: {sig['signal']}  (Confidence: {sig['confidence']}%)",
        f"💲 السعر الحالي: {sig['price']}",
        f"📊 Score: {sig['score']}  —  RSI: {sig['rsi']}  —  MACD_hist: {sig['macd_hist']}",
    ]
    if sig.get('vwap') is not None:
        lines.append(f"🔁 VWAP: {sig['vwap']}")
    if sig.get('atr') is not None:
        lines.append(f"🌪 ATR(14): {sig['atr']}")
    if sig.get('sl') is not None and sig.get('tp') is not None:
        lines.append(f"🛑 SL: {sig['sl']}  ✅ TP: {sig['tp']}")
    lines.append('— أسباب الإشارة: ' + ', '.join(sig['reasons']))
    return "\n".join(lines)

@bot.message_handler(commands=['status'])
def handle_status(message):
    global last_signal
    if last_signal:
        text = format_message(last_signal)
        bot.send_message(message.chat.id, text)
    else:
        bot.send_message(message.chat.id, "لم تُولد بعد أي إشارة، انتظر قليلًا...")

def signal_loop():
    global last_signal
    while True:
        try:
            df = fetch_klines(limit=200)
            df = compute_indicators(df)
            sig = generate_signal(df)
            last_signal = sig
            msg = format_message(sig)
            bot.send_message(CHAT_ID, msg)
            logging.info(f"Sent signal: {sig['signal']} price={sig['price']} score={sig['score']}")
        except Exception as e:
            logging.exception('Error in signal loop:')
        time.sleep(LOOP_SECONDS)

def start_bot():
    # send startup message
    try:
        bot.send_message(CHAT_ID, f"✅ Enhanced Binance Futures bot started. Mode: {'TESTNET' if TESTNET else 'LIVE'}\nInterval: {LOOP_SECONDS}s | Frame: {FRAME}")
    except Exception as e:
        logging.warning('Could not send startup message: %s', e)
    # start polling in background thread to allow /status
    t = threading.Thread(target=lambda: bot.polling(none_stop=True, interval=3), daemon=True)
    t.start()
    # start signal generation loop (blocking)
    signal_loop()

if __name__ == '__main__':
    if not TELEGRAM_TOKEN or not CHAT_ID:
        logging.error('TELEGRAM_TOKEN and CHAT_ID must be set as environment variables.')
        raise SystemExit('Missing TELEGRAM_TOKEN or CHAT_ID')
    start_bot()
