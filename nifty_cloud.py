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

NSE_HOLIDAYS = {
    "2026-11-24", "2026-12-25",
    "2027-01-26", "2027-02-19", "2027-03-08", "2027-03-22", "2027-03-26",
    "2027-04-14", "2027-04-15", "2027-05-01", "2027-05-21", "2027-08-15",
    "2027-10-02", "2027-10-20", "2027-10-29", "2027-11-15", "2027-12-25"
}

def floor_100(p):
    return int(p // 100) * 100

def ceil_100(p):
    return (int(p // 100) * 100) + 100

def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=2)

def load_or_init_state(today_str):
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if isinstance(data, dict) and "true_res" in data:
                    return data
        except Exception:
            pass
    init_st = {
        "true_res": 26000,
        "true_sup": 25300,
        "support_ladder":,
        "resistance_ladder":,
        "position": "FLAT",
        "entry_price": None,
        "entry_mode": None,
        "trail_stop": None,
        "last_milestone": None,
        "blocked_dir_today": None,
        "probe_side": None,
        "probe_hours": 0,
        "active_date": today_str,
        "hr_bucket": -1,
        "eval_bucket": -1,
        "hr_open": None,
        "hr_high": None,
        "hr_low": None,
        "days_in_structure": 1,
        "recent_closes": [],
        "learning": {
            "wins": 0,
            "losses": 0,
            "consecutive_fakeouts": 0,
            "adaptive_buffer_pts": 5.0,
            "trade_log": []
        }
    }
    save_state(init_st)
    return init_st

def send_tg(msg):
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": msg,
        "parse_mode": "Markdown"
    }).encode("utf-8")
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as r:
        print("Telegram status:", r.status)

def record_trade_outcome(st, exit_price, reason):
    learn = st.setdefault("learning", {
        "wins": 0, "losses": 0, "consecutive_fakeouts": 0,
        "adaptive_buffer_pts": 5.0, "trade_log": []
    })
    ep = float(st.get("entry_price") or exit_price)
    pos = st.get("position", "FLAT")
    pts = round((exit_price - ep) if pos == "LONG" else (ep - exit_price), 2)
    is_win = pts > 15.0

    if is_win:
        learn["wins"] = int(learn.get("wins", 0)) + 1
        learn["consecutive_fakeouts"] = 0
        learn["adaptive_buffer_pts"] = max(5.0, float(learn.get("adaptive_buffer_pts", 5.0)) - 5.0)
    else:
        learn["losses"] = int(learn.get("losses", 0)) + 1
        learn["consecutive_fakeouts"] = int(learn.get("consecutive_fakeouts", 0)) + 1
        learn["adaptive_buffer_pts"] = min(20.0, float(learn.get("adaptive_buffer_pts", 5.0)) + 5.0)

    log = learn.get("trade_log", [])
    log.append({"dir": pos, "mode": st.get("entry_mode"), "entry": ep, "exit": exit_price, "pts": pts, "reason": reason})
    learn["trade_log"] = log[-15:]
    return pts, learn["adaptive_buffer_pts"]

def get_1h_bucket(ist_now):
    mins = (ist_now.hour * 60 + ist_now.minute) - (9 * 60 + 15)
    return max(0, mins // 60)

def run_once():
    ist_now = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)
    today_str = ist_now.strftime("%Y-%m-%d")
    cur_t = ist_now.time()

    if ist_now.weekday() >= 5 or today_str in NSE_HOLIDAYS:
        print(f"Market closed ({today_str}). Exiting silently.")
        return

    api = SmartConnect(api_key=API_KEY)
    ses = api.generateSession(CLIENT_ID, PIN, pyotp.TOTP(TOTP_SECRET).now())
    if not ses.get("status"):
        raise Exception(f"Login failed: {ses}")
    time.sleep(2)

    q = api.ltpData(EXCHANGE, TRADING_SYMBOL, SYMBOL_TOKEN)["data"]
    ltp = float(q["ltp"])
    d_op = float(q.get("open", ltp)) or ltp
    d_hi = float(q.get("high", ltp)) or ltp
    d_lo = float(q.get("low", ltp)) or ltp
    prev_close = float(q.get("close", ltp)) or ltp

    if cur_t >= datetime.time(12, 0) and d_op == d_hi == d_lo == ltp:
        print("Unscheduled market holiday detected. Exiting silently.")
        return

    st = load_or_init_state(today_str)
    if st.get("active_date") != today_str:
        st["active_date"] = today_str
        st["probe_side"], st["probe_hours"], st["blocked_dir_today"] = None, 0, None
        st["hr_bucket"], st["eval_bucket"], st["hr_open"], st["hr_high"], st["hr_low"] = -1, -1, None, None, None

    r_val = int(st["true_res"])
    s_val = int(st["true_sup"])
    sup_ladder = st.get("support_ladder", [25300, 25200, 25100])
    res_ladder = st.get("resistance_ladder", [26000])
    pos = st.get("position", "FLAT")
    trail = st.get("trail_stop")
    buf = float(st.get("learning", {}).get("adaptive_buffer_pts", 5.0))
    atm = int(round(ltp / 50.0) * 50)

    recent = st.get("recent_closes", [])
    if recent:
        last_c = recent[-1]
        prev_bearish = float(last_c["close"]) < float(last_c["open"])
        prev_bullish = float(last_c["close"]) > float(last_c["open"])
    else:
        prev_bearish = prev_close < 25884.0
        prev_bullish = prev_close > 25884.0

    # ================= 1. PRE-OPEN DISCOVERY CHECK (9:08 - 9:14 AM IST) =================
    if cur_t < datetime.time(9, 15):
        pre_p = ltp
        st["hr_bucket"], st["eval_bucket"] = 0, -1
        st["hr_open"], st["hr_high"], st["hr_low"] = pre_p, pre_p, pre_p
        prev_floor = floor_100(prev_close)
        prev_ceil = ceil_100(prev_close)

        if pos == "FLAT" and prev_bearish and (pre_p < (s_val - buf) or pre_p < (prev_floor - buf)):
            exact_sl = s_val if pre_p < s_val else prev_floor
            new_res_ladder = sorted(list(set(res_ladder + [exact_sl])))[:4]
            next_sup = next((lvl for lvl in sup_ladder if lvl < pre_p), floor_100(pre_p) - 100)
            st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "SHORT", pre_p, "912_CONT", exact_sl, floor_100(pre_p)
            st["true_res"], st["true_sup"], st["resistance_ladder"] = exact_sl, next_sup, new_res_ladder
            msg = (
                f"🔻 *SIGNAL: ENTER SHORT — `NIFTY {atm} PE` (9:12 AM Bearish Continuation)*\n"
                f"• *Discovered Open:* `{pre_p}` (Cleared `{exact_sl}` by `>{buf}` pts after Bearish Close `{prev_close}`)\n"
                f"• *Exact Stop-Loss:* `{exact_sl}` | *Support Targets:* `{sup_ladder}`\n"
                f"• *Logic:* Pre-open confirmed bearish trend continuation below `{exact_sl}`."
            )
        elif pos == "FLAT" and prev_bullish and (pre_p > (r_val + buf) or pre_p > (prev_ceil + buf)):
            exact_sl = r_val if pre_p > r_val else prev_ceil
            new_sup_ladder = sorted(list(set(sup_ladder + [exact_sl])), reverse=True)[:4]
            next_res = next((lvl for lvl in res_ladder if lvl > pre_p), ceil_100(pre_p) + 100)
            st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "LONG", pre_p, "912_CONT", exact_sl, ceil_100(pre_p)
            st["true_sup"], st["true_res"], st["support_ladder"] = exact_sl, next_res, new_sup_ladder
            msg = (
                f"🚀 *SIGNAL: ENTER LONG — `NIFTY {atm} CE` (9:12 AM Bullish Continuation)*\n"
                f"• *Discovered Open:* `{pre_p}` (Cleared `{exact_sl}` by `>{buf}` pts after Bullish Close `{prev_close}`)\n"
                f"• *Exact Stop-Loss:* `{exact_sl}` | *Resistance Targets:* `{res_ladder}`\n"
                f"• *Logic:* Pre-open confirmed bullish trend continuation above `{exact_sl}`."
            )
        elif pre_p > r_val:
            st["probe_side"], st["probe_hours"] = "ABOVE_RES", 0
            msg = f"🌅 *9:12 AM PRE-OPEN: UNCHARTED GAP ABOVE `{r_val}`*\n• *Price:* `{pre_p}` | *Res:* `{res_ladder}` | *Sup:* `{sup_ladder}` | *Adaptive Buffer:* `{buf}` pts\n• *Logic:* Opened above `{r_val}`. Watching next 2 x 1H candles for bearish 1H close with High < `{r_val}` (SHORT, SL `{r_val}`)."
        elif pre_p < s_val:
            st["probe_side"], st["probe_hours"] = "BELOW_SUP", 0
            msg = f"🌅 *9:12 AM PRE-OPEN: UNCHARTED GAP BELOW `{s_val}`*\n• *Price:* `{pre_p}` | *Sup:* `{sup_ladder}` | *Res:* `{res_ladder}` | *Adaptive Buffer:* `{buf}` pts\n• *Logic:* Opened below `{s_val}`. Watching next 2 x 1H candles for bullish 1H close with Low > `{s_val}` (LONG, SL `{s_val}`)."
        else:
            msg = f"🌅 *9:12 AM PRE-OPEN: INSIDE STRUCTURE*\n• *Price:* `{pre_p}` | *Sup:* `{sup_ladder}` | *Res:* `{res_ladder}` | *Pos:* `{pos}` | *Buffer:* `{buf}` pts\n• *Logic:* Inside active structure. Vigilant 15m/1H engine armed."
        save_state(st)
        send_tg(msg)
        return
    # ================= 2. VIGILANT INTRADAY 15-MIN & 1-HOUR ENGINE (9:15 AM - 3:25 PM) =================
    if cur_t < datetime.time(15, 25):
        bucket = get_1h_bucket(ist_now)
        prev_bucket = int(st.get("hr_bucket", -1))

        # A. Live Trailing Stop & Ratchet Management (Runs every 15 mins)
        if pos == "LONG":
            cur_mile = floor_100(ltp)
            last_m = int(st.get("last_milestone") or floor_100(float(st.get("entry_price") or ltp)))
            if cur_mile > last_m:
                new_sl = max(float(trail or s_val), float(cur_mile - 100))
                st["last_milestone"] = cur_mile
                if new_sl > float(trail or 0):
                    st["trail_stop"] = new_sl
                    trail = new_sl
                    send_tg(f"📈 *TRAILING SL RATCHETED (LONG)*\n• *LTP:* `{ltp}` cleared `{cur_mile}`\n• *New Trailing SL:* `{new_sl}`")
            if trail is not None and ltp < float(trail):
                pts, new_buf = record_trade_outcome(st, ltp, "TRAIL_SL_HIT")
                st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "FLAT", None, None, None, None
                st["blocked_dir_today"] = "LONG"
                save_state(st)
                send_tg(f"🛑 *EXIT LONG: TRAILING SL HIT*\n• *Exit Price:* `{ltp}` (< SL `{trail}`) | *P&L:* `{pts:+.2f}` pts\n• *Adaptive Buffer:* `{new_buf}` pts | *Status:* `FLAT`")
                return

        elif pos == "SHORT":
            cur_mile = ceil_100(ltp)
            last_m = int(st.get("last_milestone") or ceil_100(float(st.get("entry_price") or ltp)))
            if cur_mile < last_m:
                new_sl = min(float(trail or r_val), float(cur_mile + 100))
                st["last_milestone"] = cur_mile
                if trail is None or new_sl < float(trail):
                    st["trail_stop"] = new_sl
                    trail = new_sl
                    send_tg(f"📉 *TRAILING SL RATCHETED (SHORT)*\n• *LTP:* `{ltp}` broke `{cur_mile}`\n• *New Trailing SL:* `{new_sl}`")
            if trail is not None and ltp > float(trail):
                pts, new_buf = record_trade_outcome(st, ltp, "TRAIL_SL_HIT")
                st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "FLAT", None, None, None, None
                st["blocked_dir_today"] = "SHORT"
                save_state(st)
                send_tg(f"🛑 *EXIT SHORT: TRAILING SL HIT*\n• *Exit Price:* `{ltp}` (> SL `{trail}`) | *P&L:* `{pts:+.2f}` pts\n• *Adaptive Buffer:* `{new_buf}` pts | *Status:* `FLAT`")
                return

        # B. Evaluate Completed 1-Hour Candle when hour bucket advances
        if prev_bucket != -1 and bucket > prev_bucket and st.get("hr_open") is not None and st.get("eval_bucket") != prev_bucket:
            c_open = float(st["hr_open"])
            c_high = float(st["hr_high"])
            c_low = float(st["hr_low"])
            c_close = ltp
            st["eval_bucket"] = prev_bucket
            blocked = st.get("blocked_dir_today")

            # Case 1: Probing above resistance
            if st.get("probe_side") == "ABOVE_RES" or c_high > r_val:
                if c_close < r_val and c_high < (r_val + buf * 2) and c_close < c_open:
                    # 1H Uncharted Territory Trap Reversal -> SHORT
                    if pos == "FLAT" and blocked != "SHORT":
                        st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "SHORT", c_close, "1H_TRAP_REV", float(r_val), floor_100(c_close)
                        st["probe_side"], st["probe_hours"] = None, 0
                        send_tg(f"🔻 *SIGNAL: ENTER SHORT — `NIFTY {atm} PE` (1H Trap Reversal)*\n• *1H Close:* `{c_close}` rejected `{r_val}` (High `{c_high}`)\n• *Stop-Loss:* `{r_val}` | *Targets:* `{sup_ladder}`")
                elif c_close > (r_val + buf):
                    st["probe_side"] = "ABOVE_RES"
                    st["probe_hours"] = int(st.get("probe_hours", 0)) + 1
                    if st["probe_hours"] >= 2 and pos == "FLAT" and blocked != "LONG":
                        # 2-Hour Sustained Breakout -> LONG + Polarity Flip
                        new_sup_ladder = sorted(list(set(sup_ladder + [r_val])), reverse=True)[:4]
                        rem_res = [lvl for lvl in res_ladder if lvl > c_close]
                        next_res = rem_res[0] if rem_res else ceil_100(c_close) + 100
                        if not rem_res:
                            rem_res = [next_res]
                        st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "LONG", c_close, "2H_BREAKOUT", float(r_val), ceil_100(c_close)
                        st["true_sup"], st["true_res"] = r_val, next_res
                        st["support_ladder"], st["resistance_ladder"] = new_sup_ladder, rem_res
                        st["probe_side"], st["probe_hours"] = None, 0
                        send_tg(f"🚀 *SIGNAL: ENTER LONG — `NIFTY {atm} CE` (2H Sustained Breakout)*\n• *2nd 1H Close:* `{c_close}` held above `{r_val}`\n• *Polarity Flip:* `{r_val}` is now Support | *New Sup Ladder:* `{new_sup_ladder}`\n• *Stop-Loss:* `{r_val}` | *Next Res:* `{next_res}`")

            # Case 2: Probing below support
            elif st.get("probe_side") == "BELOW_SUP" or c_low < s_val:
                if c_close > s_val and c_low > (s_val - buf * 2) and c_close > c_open:
                    # 1H Uncharted Territory Trap Reversal -> LONG
                    if pos == "FLAT" and blocked != "LONG":
                        st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "LONG", c_close, "1H_TRAP_REV", float(s_val), ceil_100(c_close)
                        st["probe_side"], st["probe_hours"] = None, 0
                        send_tg(f"🚀 *SIGNAL: ENTER LONG — `NIFTY {atm} CE` (1H Trap Reversal)*\n• *1H Close:* `{c_close}` reclaimed `{s_val}` (Low `{c_low}`)\n• *Stop-Loss:* `{s_val}` | *Targets:* `{res_ladder}`")
                elif c_close < (s_val - buf):
                    st["probe_side"] = "BELOW_SUP"
                    st["probe_hours"] = int(st.get("probe_hours", 0)) + 1
                    if st["probe_hours"] >= 2 and pos == "FLAT" and blocked != "SHORT":
                        # 2-Hour Sustained Breakdown -> SHORT + Polarity Flip
                        new_res_ladder = sorted(list(set(res_ladder + [s_val])))[:4]
                        rem_sup = [lvl for lvl in sup_ladder if lvl < c_close]
                        next_sup = rem_sup[0] if rem_sup else floor_100(c_close) - 100
                        if not rem_sup:
                            rem_sup = [next_sup]
                        st["position"], st["entry_price"], st["entry_mode"], st["trail_stop"], st["last_milestone"] = "SHORT", c_close, "2H_BREAKDOWN", float(s_val), floor_100(c_close)
                        st["true_res"], st["true_sup"] = s_val, next_sup
                        st["resistance_ladder"], st["support_ladder"] = new_res_ladder, rem_sup
                        st["probe_side"], st["probe_hours"] = None, 0
                        send_tg(f"🔻 *SIGNAL: ENTER SHORT — `NIFTY {atm} PE` (2H Sustained Breakdown)*\n• *2nd 1H Close:* `{c_close}` held below `{s_val}`\n• *Polarity Flip:* `{s_val}` is now Resistance | *New Res Ladder:* `{new_res_ladder}`\n• *Stop-Loss:* `{s_val}` | *Next Sup:* `{next_sup}`")

            # Start tracking the new 1H candle bucket
            st["hr_bucket"] = bucket
            st["hr_open"], st["hr_high"], st["hr_low"] = ltp, ltp, ltp
        elif prev_bucket == -1 or st.get("hr_open") is None:
            st["hr_bucket"] = bucket
            st["hr_open"], st["hr_high"], st["hr_low"] = ltp, ltp, ltp
        else:
            st["hr_high"] = max(float(st["hr_high"]), ltp)
            st["hr_low"] = min(float(st["hr_low"]), ltp)

        save_state(st)
        print(f"[{ist_now.strftime('%H:%M')} IST] LTP={ltp} | Pos={st['position']} | Sup={st['true_sup']} | Res={st['true_res']}")
        return

    # ================= 3. DAILY CLOSE VERDICT (3:25 PM - 3:35 PM IST) =================
    if cur_t <= datetime.time(15, 45):
        recent.append({"date": today_str, "open": d_op, "high": d_hi, "low": d_lo, "close": ltp})
        st["recent_closes"] = recent[-10:]
        st["days_in_structure"] = int(st.get("days_in_structure", 1)) + 1
        learn = st.get("learning", {})
        save_state(st)
        msg = (
            f"🔔 *3:30 PM IST DAILY STRUCTURE VERDICT ({today_str})*\n"
            f"• *Close:* `{ltp}` (O: `{d_op}` | H: `{d_hi}` | L: `{d_lo}`)\n"
            f"• *Active Position:* `{st['position']}` | *Trail SL:* `{st['trail_stop']}`\n"
            f"• *Support Ladder:* `{st['support_ladder']}` | *Resistance Ladder:* `{st['resistance_ladder']}`\n"
            f"• *Stats:* Wins `{learn.get('wins', 0)}` / Losses `{learn.get('losses', 0)}` | *Buffer:* `{buf}` pts"
        )
        send_tg(msg)
        return

    print(f"After market hours ({ist_now.strftime('%H:%M')} IST). Exiting silently.")

if __name__ == "__main__":
    run_once()
