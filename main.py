#!/usr/bin/env python3
"""Solana 1H paper-trading bot for the bars-replay/v1 harness.

Original design for this entry (Dec 25 Wave 2) -- a cross-sectional
momentum rotation, deliberately unlike a plain channel breakout:

  * Trend gate per symbol: EMA(7) above EMA(24) and close above EMA(24).
  * Momentum score per symbol: 6h and 18h returns normalised by the
    symbol's own hourly volatility, plus the EMA spread, minus an RSI
    exhaustion penalty.  Symbols are ranked against each other every
    bar; the bot holds the strongest few names rather than everything
    that ticks up.
  * RSI(14) filter: entries only in the 48..74 band (momentum present,
    not yet blow-off); an RSI above 78 with a large gain exits.
  * Volatility sizing: position fraction scales inversely with hourly
    realised volatility, capped below the harness max-weight cap and
    by a slice of the latest pool depth so impact stays small.
  * Exits: volatility-scaled hard stop, trailing give-back stop once
    in profit, trend break (EMA7<EMA24 with RSI<45), stale-position
    timeout, and rotation out when a held name falls clearly behind
    the best non-held name (hysteresis avoids churn).
  * Activity guard: the scored window is short (72 hourly bars) and
    needs a minimum trade count, so if fills are lagging late in the
    window the weakest holding is rotated into the strongest outsider,
    and early on a small probe position is allowed when nothing passes
    the full gate but the best name is near-neutral.

Long only, deterministic, standard library only, no network, no
randomness, no clock.  Protocol: NDJSON on stdin; "hello"/"done" get
no reply; every "batch" gets one {"type":"reply","seq":...,"orders":
[...]} line.  Warm-up batches (seq < hello.warmup_bars) are recorded
but never traded.  Fills and the account snapshot in each batch are
authoritative for held quantity, entry cost, cash and equity, so a
sell always offers the quantity actually held.
"""

import json
import math
import sys

EMA_FAST = 7
EMA_SLOW = 24
RSI_PERIOD = 14
VOL_WINDOW = 24
MOM_SHORT = 6
MOM_LONG = 18
MIN_BARS = 26
MAX_NAMES = 4
TARGET_NAMES = 3
BASE_FRACTION = 0.20
MIN_FRACTION = 0.07
MAX_FRACTION = 0.23
REFERENCE_VOL = 0.012       # hourly sigma at which BASE_FRACTION applies
DEPTH_FRACTION = 0.01       # never trade more than 1% of pool depth
BUY_SLIPPAGE_BPS = 120
SELL_SLIPPAGE_BPS = 150
ROTATION_MARGIN = 0.85      # score gap needed to rotate a holding out
ROTATION_EVERY = 4          # tradable batches between rotation checks
PROBE_AFTER = 10            # tradable batches before probe entries
ACTIVITY_AFTER = 44         # tradable batches before forcing rotation
MIN_TRADES_TARGET = 9
MAX_HOLD_BARS = 60
PENDING_TIMEOUT = 4
COOLDOWN_BARS = 5
FALLBACK_EQUITY = 10_000_000_000  # 10k USDC in raw units


def inum(value, default=0):
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def fnum(value, default=0.0):
    if isinstance(value, bool) or value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class SymbolState:
    __slots__ = ("closes", "highs", "depth", "qty", "entry_price",
                 "peak", "entry_bar", "bar_count", "pending_side",
                 "pending_since", "cooldown_until")

    def __init__(self):
        self.closes = []
        self.highs = []
        self.depth = 0
        self.qty = 0            # raw qty units, from account/fills
        self.entry_price = 0.0  # raw price units
        self.peak = 0.0
        self.entry_bar = -1
        self.bar_count = 0
        self.pending_side = None
        self.pending_since = -1
        self.cooldown_until = -1

    def add_bar(self, bar):
        close = fnum(bar.get("c", bar.get("close")))
        if close <= 0:
            return False
        high = fnum(bar.get("h", bar.get("high")), close)
        self.closes.append(close)
        self.highs.append(high if high > 0 else close)
        depth = bar.get("c_depth") or bar.get("o_depth") or []
        if isinstance(depth, list) and depth:
            vals = [inum(d) for d in depth if inum(d) > 0]
            if vals:
                self.depth = min(vals)
        self.bar_count += 1
        if self.qty > 0 and self.highs[-1] > self.peak:
            self.peak = self.highs[-1]
        if len(self.closes) > 500:
            del self.closes[:150]
            del self.highs[:150]
        return True

    def ema(self, span):
        n = len(self.closes)
        if n < span:
            return 0.0
        value = sum(self.closes[:span]) / span
        k = 2.0 / (span + 1)
        for close in self.closes[span:]:
            value += k * (close - value)
        return value

    def rsi(self):
        n = len(self.closes)
        if n <= RSI_PERIOD:
            return 50.0
        gains = 0.0
        losses = 0.0
        for i in range(n - RSI_PERIOD, n):
            diff = self.closes[i] - self.closes[i - 1]
            if diff > 0:
                gains += diff
            else:
                losses -= diff
        if losses <= 0:
            return 100.0 if gains > 0 else 50.0
        rs = (gains / RSI_PERIOD) / (losses / RSI_PERIOD)
        return 100.0 - 100.0 / (1.0 + rs)

    def hourly_vol(self):
        n = len(self.closes)
        window = min(VOL_WINDOW, n - 1)
        if window < 4:
            return REFERENCE_VOL
        rets = []
        for i in range(n - window, n):
            prev = self.closes[i - 1]
            if prev > 0 and self.closes[i] > 0:
                rets.append(math.log(self.closes[i] / prev))
        if len(rets) < 4:
            return REFERENCE_VOL
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        vol = math.sqrt(var)
        return min(max(vol, 0.0015), 0.08)

    def momentum(self, bars):
        if len(self.closes) <= bars:
            return 0.0
        base = self.closes[-bars - 1]
        if base <= 0:
            return 0.0
        return self.closes[-1] / base - 1.0

    def score(self):
        """Volatility-normalised momentum score; ~0 is neutral."""
        vol = self.hourly_vol()
        fast = self.ema(EMA_FAST)
        slow = self.ema(EMA_SLOW)
        if fast <= 0 or slow <= 0 or self.closes[-1] <= 0:
            return -99.0
        spread = (fast - slow) / self.closes[-1]
        value = (self.momentum(MOM_LONG) / (vol * math.sqrt(MOM_LONG))
                 + 0.7 * self.momentum(MOM_SHORT)
                 / (vol * math.sqrt(MOM_SHORT))
                 + 1.4 * spread / (vol * 3.0))
        rsi = self.rsi()
        if rsi > 74.0:
            value -= (rsi - 74.0) / 18.0
        elif rsi < 42.0:
            value -= (42.0 - rsi) / 30.0
        return value

    def trend_up(self):
        fast = self.ema(EMA_FAST)
        slow = self.ema(EMA_SLOW)
        return fast > slow > 0 and self.closes[-1] > slow


class Strategy:
    def __init__(self):
        self.symbols = {}
        self.scales = {}        # symbol -> (price_scale, qty_scale)
        self.cash = 0
        self.equity = 0
        self.warmup_bars = 0
        self.max_weight_bps = 2500
        self.max_orders = 16
        self.max_open = 10
        self.min_notional = 1_000_000
        self.quote_scale = 6
        self.tradable_batches = 0
        self.filled_trades = 0
        self.order_counter = 0
        self.batch_counter = 0
        self.peak_equity = 0

    def state(self, symbol):
        st = self.symbols.get(symbol)
        if st is None:
            st = SymbolState()
            self.symbols[symbol] = st
        return st

    # -- inbound ------------------------------------------------------
    def handle_hello(self, msg):
        self.warmup_bars = inum(msg.get("warmup_bars"), 0)
        for info in msg.get("symbols") or []:
            if isinstance(info, dict) and info.get("symbol"):
                sym = str(info["symbol"])
                self.scales[sym] = (inum(info.get("price_scale"), 6),
                                    inum(info.get("qty_scale"), 6))
                self.state(sym)
        capital = msg.get("capital") or {}
        self.quote_scale = inum(capital.get("quote_scale"), 6)
        units = inum(capital.get("quote_units"))
        if units > 0:
            self.cash = units
            self.equity = units
        caps = msg.get("caps") or {}
        self.max_weight_bps = inum(caps.get("max_weight_bps"), 2500)
        self.max_orders = max(1, inum(caps.get("max_orders_per_bar"), 16))
        self.max_open = max(1, inum(caps.get("max_open_positions"), 10))
        fees = msg.get("fees") or {}
        self.min_notional = inum(fees.get("min_notional_quote_units"),
                                 1_000_000)

    def apply_account(self, account):
        if not isinstance(account, dict):
            return
        cash = inum(account.get("cash_quote_units"), -1)
        if cash >= 0:
            self.cash = cash
        equity = inum(account.get("equity_quote_units"), -1)
        if equity > 0:
            self.equity = equity
        positions = account.get("positions")
        if isinstance(positions, list):
            seen = set()
            for pos in positions:
                if not isinstance(pos, dict) or not pos.get("symbol"):
                    continue
                sym = str(pos["symbol"])
                seen.add(sym)
                st = self.state(sym)
                qty = inum(pos.get("qty"))
                cost = inum(pos.get("cost_quote_units"))
                if qty > 0:
                    if st.qty <= 0 and st.entry_bar < 0:
                        st.entry_bar = st.bar_count
                    st.qty = qty
                    price_scale, qty_scale = self.scales.get(sym, (6, 6))
                    if cost > 0:
                        # cost = qty_units * price_usd (quote units);
                        # recover the entry price in raw price units.
                        exponent = price_scale + qty_scale - self.quote_scale
                        st.entry_price = cost * (10.0 ** exponent) / qty
                    if st.peak <= 0 and st.closes:
                        st.peak = max(st.closes[-1], st.entry_price)
                else:
                    st.qty = 0
            # Snapshot is authoritative: anything absent is flat.
            for sym, st in self.symbols.items():
                if sym not in seen and st.pending_side != "buy":
                    if st.qty > 0:
                        st.qty = 0
                        st.entry_price = 0.0
                        st.peak = 0.0
                        st.entry_bar = -1

    def apply_fills(self, fills):
        if not isinstance(fills, list):
            return
        for fill in fills:
            if not isinstance(fill, dict) or not fill.get("symbol"):
                continue
            st = self.state(str(fill["symbol"]))
            st.pending_side = None
            if fill.get("status") != "filled":
                continue
            self.filled_trades += 1
            qty = inum(fill.get("qty"))
            price = fnum(fill.get("price"))
            side = str(fill.get("side", "")).lower()
            if side == "buy" and qty > 0:
                if st.qty > 0 and st.entry_price > 0 and price > 0:
                    st.entry_price = ((st.entry_price * st.qty
                                       + price * qty) / (st.qty + qty))
                elif price > 0:
                    st.entry_price = price
                st.qty += qty
                if st.entry_bar < 0:
                    st.entry_bar = st.bar_count
                st.peak = max(st.peak, price)
            elif side == "sell" and qty > 0:
                st.qty = max(0, st.qty - qty)
                if st.qty == 0:
                    st.entry_price = 0.0
                    st.peak = 0.0
                    st.entry_bar = -1

    # -- orders -------------------------------------------------------
    def client_id(self, seq, symbol, side):
        self.order_counter += 1
        clean = "".join(ch for ch in symbol if ch.isalnum()) or "SYM"
        return "w2-%s-%s-%s-%d" % (seq, clean, side, self.order_counter)

    def equity_units(self):
        if self.equity > 0:
            return self.equity
        if self.cash > 0:
            return self.cash
        return FALLBACK_EQUITY

    def buy_order(self, seq, symbol, st, cash_left, scale=1.0):
        equity = self.equity_units()
        vol = st.hourly_vol()
        fraction = BASE_FRACTION * REFERENCE_VOL / vol
        fraction = max(MIN_FRACTION, min(MAX_FRACTION, fraction)) * scale
        weight_cap = (self.max_weight_bps - 200) / 10000.0
        fraction = min(fraction, weight_cap)
        notional = int(equity * fraction)
        notional = min(notional, int(cash_left * 0.97))
        if st.depth > 0:
            notional = min(notional, int(st.depth * DEPTH_FRACTION))
        if notional < max(self.min_notional, 1):
            return None
        return {"side": "buy",
                "client_id": self.client_id(seq, symbol, "buy"),
                "symbol": symbol,
                "notional_quote_units": str(notional),
                "max_slippage_bps": BUY_SLIPPAGE_BPS}, notional

    def sell_order(self, seq, symbol, st):
        if st.qty <= 0:
            return None
        return {"side": "sell",
                "client_id": self.client_id(seq, symbol, "sell"),
                "symbol": symbol,
                "qty": str(int(st.qty)),
                "max_slippage_bps": SELL_SLIPPAGE_BPS}

    # -- decisions ----------------------------------------------------
    def exit_reason(self, st):
        close = st.closes[-1]
        entry = st.entry_price
        vol = st.hourly_vol()
        if entry > 0:
            gain = close / entry - 1.0
            stop = min(0.09, max(0.04, 3.5 * vol))
            if gain <= -stop:
                return "hard_stop"
            if gain >= 0.18 and st.rsi() >= 78.0:
                return "exhaustion"
            if st.peak > entry * 1.04:
                giveback = min(0.08, max(0.035, 2.8 * vol))
                if close <= st.peak * (1.0 - giveback):
                    return "trailing"
            if (st.entry_bar >= 0
                    and st.bar_count - st.entry_bar >= MAX_HOLD_BARS
                    and gain < 0.01):
                return "stale"
        if not st.trend_up() and st.rsi() < 45.0:
            return "trend_break"
        return None

    def decide(self, seq, touched):
        equity = self.equity_units()
        self.peak_equity = max(self.peak_equity, equity)
        # Drawdown guard: halve new size once equity is 12% off its
        # peak, well before the 25% guardrail can bite.
        dd_scale = 0.5 if (self.peak_equity > 0
                           and equity < self.peak_equity * 0.88) else 1.0
        orders = []
        for st in self.symbols.values():
            if (st.pending_side is not None
                    and self.batch_counter - st.pending_since
                    > PENDING_TIMEOUT):
                st.pending_side = None

        ranked = []
        for sym in touched:
            st = self.symbols[sym]
            if len(st.closes) >= MIN_BARS:
                ranked.append((st.score(), sym))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        score_of = {sym: score for score, sym in ranked}
        best_outsider = None
        for score, sym in ranked:
            st = self.symbols[sym]
            if st.qty <= 0 and st.pending_side is None:
                best_outsider = (score, sym)
                break

        # 1) Protective exits first.
        sold = set()
        for sym in touched:
            st = self.symbols[sym]
            if st.qty > 0 and st.pending_side is None:
                if self.exit_reason(st) is not None:
                    order = self.sell_order(seq, sym, st)
                    if order is not None:
                        orders.append(order)
                        sold.add(sym)
                        st.pending_side = "sell"
                        st.pending_since = self.batch_counter
                        st.cooldown_until = st.bar_count + COOLDOWN_BARS

        # 2) Rotation: a holding clearly behind the best outsider, or
        #    forced late-window rotation for the minimum trade count.
        held = [sym for sym in touched
                if self.symbols[sym].qty > 0
                and self.symbols[sym].pending_side is None
                and sym in score_of]
        force = (self.tradable_batches >= ACTIVITY_AFTER
                 and self.filled_trades + len(orders) < MIN_TRADES_TARGET
                 and self.tradable_batches % 6 == 0)
        rotate_check = (self.tradable_batches % ROTATION_EVERY == 0
                        or force)
        if rotate_check and held and best_outsider is not None:
            weakest = min(held, key=lambda s: (score_of[s], s))
            gap = best_outsider[0] - score_of[weakest]
            if gap >= ROTATION_MARGIN or (force and gap > 0.15):
                st = self.symbols[weakest]
                order = self.sell_order(seq, weakest, st)
                if order is not None:
                    orders.append(order)
                    sold.add(weakest)
                    st.pending_side = "sell"
                    st.pending_since = self.batch_counter
                    st.cooldown_until = st.bar_count + COOLDOWN_BARS

        # 3) Entries: strongest gated names up to the target count.
        open_count = sum(1 for sym, st in self.symbols.items()
                         if sym not in sold
                         and (st.qty > 0 or st.pending_side == "buy"))
        slots = min(MAX_NAMES, self.max_open) - open_count
        cash_left = self.cash if self.cash > 0 else self.equity_units()
        probe = (open_count < 2
                 and self.tradable_batches >= PROBE_AFTER)
        for score, sym in ranked:
            if slots <= 0 or len(orders) >= self.max_orders:
                break
            st = self.symbols[sym]
            if st.qty > 0 or st.pending_side is not None or sym in sold:
                continue
            if st.bar_count <= st.cooldown_until:
                continue
            rsi = st.rsi()
            gated = (score > 0.25 and st.trend_up()
                     and 48.0 <= rsi <= 74.0)
            scale = 1.0
            if not gated:
                # Probe: near-neutral best name, half size, only while
                # the book is nearly empty so capital is not idle all
                # window; never probe into a clear downtrend.
                if not (probe and score > -0.2 and rsi >= 44.0
                        and st.ema(EMA_FAST) > st.ema(EMA_SLOW) * 0.995):
                    continue
                scale = 0.5
            if open_count >= TARGET_NAMES and score < 0.9:
                continue
            made = self.buy_order(seq, sym, st, cash_left,
                                  scale * dd_scale)
            if made is None:
                continue
            order, notional = made
            orders.append(order)
            cash_left -= notional
            st.pending_side = "buy"
            st.pending_since = self.batch_counter
            slots -= 1
            open_count += 1
        return orders[:self.max_orders]

    def handle_batch(self, msg):
        self.batch_counter += 1
        seq = inum(msg.get("seq"), self.batch_counter)
        touched = []
        for bar in msg.get("bars") or []:
            if isinstance(bar, dict) and bar.get("symbol"):
                sym = str(bar["symbol"])
                if self.state(sym).add_bar(bar) and sym not in touched:
                    touched.append(sym)
        self.apply_fills(msg.get("fills"))
        self.apply_account(msg.get("account"))
        if seq < self.warmup_bars:
            return {"type": "reply", "seq": seq, "orders": []}
        self.tradable_batches += 1
        return {"type": "reply", "seq": seq,
                "orders": self.decide(seq, touched)}


def main():
    strategy = Strategy()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = str(msg.get("type") or "").lower()
        if kind == "hello":
            strategy.handle_hello(msg)
        elif kind == "done":
            break
        elif kind == "batch":
            reply = strategy.handle_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
