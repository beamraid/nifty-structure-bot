import os, json, time, datetime, urllib.request, urllib.parse, pyotp
from SmartApi import SmartConnect

API_KEY = os.environ["API_KEY"]
CLIENT_ID = os.environ["CLIENT_ID"]
PIN = os.environ["PIN"]
TOTP_SECRET = os.environ["TOTP_SECRET"]
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

EXCHANGE, TRADING_SYMBOL, SYMBOL_TOKEN = "NSE", "Nifty 50", "99926000"
STATE_FILE = "structure_state.json"

def floor_100(p):
    return int(p // 100) * 100

def ceil_100(p):
    return (int(p // 100) * 100) + 100

def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=2)

def load_or_init_state(ltp, d_op, d_hi, d_lo, today_str):
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, dict) and "true_res" in data:
                    return data
        except Exception:
            pass
    peak = max(ltp, d_op, d_hi)
    trough = min(ltp, d_op, d_lo) if min(ltp, d_op, d_lo) > 0 else ltp
    init_st = {
        "true_res": ceil_100(peak), "true_sup": floor_100(trough),
        "position": "FLAT", "trail_stop": None,
        "anchor_date": today_str, "days_in_structure": 1, "recent_closes": list()
    }
    save_state(init_st)
    return init_st

def send_tg(msg):
    url = "https://api." + "telegram.org/bot" + TELEGRAM_BOT_TOKEN + "/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as r:
        print("Telegram status:", r.status)

def run_once():
    ist_now = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)
    today_str = ist_now.strftime("%Y-%m-%d")
    cur_t = ist_now.time()

    api = SmartConnect(api_key=API_KEY)
    ses = api.generateSession(CLIENT_ID, PIN, pyotp.TOTP(TOTP_SECRET).now())
    if not ses.get("status"):
        raise Exception(f"Login failed: {ses}")
    time.sleep(2)

    res = api.ltpData(EXCHANGE, TRADING_SYMBOL, SYMBOL_TOKEN)
    q = res["data"]
    ltp = float(q["ltp"])
    d_op = float(q.get("open", ltp)) or ltp
    d_hi = float(q.get("high", ltp)) or ltp
    d_lo = float(q.get("low", ltp)) or ltp

    st = load_or_init_state(ltp, d_op, d_hi, d_lo, today_str)
    r_val, s_val, pos, trail = int(st["true_res"]), int(st["true_sup"]), st.get("position", "FLAT"), st.get("trail_stop")

    if cur_t < datetime.time(12, 0):
        pre_p = d_op if cur_t >= datetime.time(9, 15) else ltp
        if pre_p > r_val:
            st["true_res"] = ceil_100(pre_p)
            msg = f"🌅 *9:12 AM PRE-OPEN DISCOVERY: GAP UP*\n• *Price:* `{pre_p}` | *New Structure:* `{s_val}`–`{st['true_res']}` | *Pos:* `{pos}`\n• *Logic:* Gapped above `{r_val}`, shifting ceiling to `{st['true_res']}`. Wait for 3:30 PM close."
        elif pre_p < s_val:
            st["true_sup"] = floor_100(pre_p)
            msg = f"🌅 *9:12 AM PRE-OPEN DISCOVERY: GAP DOWN*\n• *Price:* `{pre_p}` | *New Structure:* `{st['true_sup']}`–`{r_val}` | *Pos:* `{pos}`\n• *Logic:* Gapped below `{s_val}`, shifting floor to `{st['true_sup']}`. Wait for 3:30 PM close."
        else:
            msg = f"🌅 *9:12 AM PRE-OPEN DISCOVERY: INSIDE STRUCTURE*\n• *Price:* `{pre_p}` | *Locked Box:* `{s_val}`–`{r_val}` | *Pos:* `{pos}`\n• *Logic:* Opening inside structure. Stay out until 3:30 PM close."
        save_state(st)
        send_tg(msg)
        return

    hist = [r for r in st.get("recent_closes", list()) if r.get("date") != today_str]
    hist.append({"date": today_str, "open": round(d_op, 2), "high": round(d_hi, 2), "low": round(d_lo, 2), "close": round(ltp, 2)})
    st["recent_closes"] = hist[-10:]
    days = int(st.get("days_in_structure", 1))
    lines = [f"• `{r['date']}`: O `{r['open']}` | H `{r['high']}` | L `{r['low']}` | C `{r['close']}`" for r in st["recent_closes"][-3:]]
    atm = int(round(ltp / 50.0) * 50)

    if pos == "LONG":
        if trail and ltp < float(trail):
            sig, logic = "🛑 *SIGNAL: EXIT LONG*", f"*Logic:* 3:30 PM close `{ltp}` broke trailing floor `{trail}`. Exit longs."
            st["position"], st["trail_stop"], st["true_res"], st["true_sup"], st["days_in_structure"] = "FLAT", None, int(trail), floor_100(min(d_lo, ltp)), 1
        else:
            nt = max(int(trail or s_val), floor_100(d_lo))
            st["trail_stop"], st["days_in_structure"] = nt, days + 1
            sig, logic = "✊ *SIGNAL: HOLD LONG*", f"*Logic:* Close `{ltp}` held above trailing support `{nt}`. Trail SL below `{nt}`."
    elif pos == "SHORT":
        if trail and ltp > float(trail):
            sig, logic = "🛑 *SIGNAL: EXIT SHORT*", f"*Logic:* 3:30 PM close `{ltp}` broke trailing ceiling `{trail}`. Exit shorts."
            st["position"], st["trail_stop"], st["true_sup"], st["true_res"], st["days_in_structure"] = "FLAT", None, int(trail), ceil_100(max(d_hi, ltp)), 1
        else:
            nt = min(int(trail or r_val), ceil_100(d_hi))
            st["trail_stop"], st["days_in_structure"] = nt, days + 1
            sig, logic = "✊ *SIGNAL: HOLD SHORT*", f"*Logic:* Close `{ltp}` held below trailing resistance `{nt}`. Trail SL above `{nt}`."
    else:
        if ltp > r_val:
            sig = f"🚀 *SIGNAL: ENTER LONG — `NIFTY {atm} CE`*"
            logic = f"*Logic:* After {days} sessions below `{r_val}`, 3:30 PM close `{ltp}` broke True Resistance `{r_val}`. Exit if daily close < `{r_val}`."
            st["position"], st["trail_stop"], st["true_sup"], st["true_res"], st["days_in_structure"] = "LONG", r_val, r_val, ceil_100(max(d_hi, ltp)) + 100, 1
        elif ltp < s_val:
            sig = f"🔻 *SIGNAL: ENTER SHORT — `NIFTY {atm} PE`*"
            logic = f"*Logic:* After {days} sessions above `{s_val}`, 3:30 PM close `{ltp}` broke True Support `{s_val}`. Exit if daily close > `{s_val}`."
            st["position"], st["trail_stop"], st["true_res"], st["true_sup"], st["days_in_structure"] = "SHORT", s_val, s_val, floor_100(min(d_lo, ltp)) - 100, 1
        else:
            if d_hi > r_val and ceil_100(d_hi) > r_val:
                st["true_res"] = ceil_100(d_hi)
            if d_lo < s_val and floor_100(d_lo) < s_val:
                st["true_sup"] = floor_100(d_lo)
            st["days_in_structure"] = days + 1
            sig = "⏸️ *SIGNAL: NO MOVE / STAY FLAT*"
            logic = f"*Logic:* 3:30 PM close `{ltp}` stayed inside `{st['true_sup']}`–`{st['true_res']}` (Session #{days}). Conditions not met—wait."
    save_state(st)
    send_tg("⚖️ *3:30 PM STRUCTURE SIGNAL*\n" + "\n".join(lines) + f"\n\n{sig}\n{logic}")

if __name__ == "__main__":
    run_once()
