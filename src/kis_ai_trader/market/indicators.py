from __future__ import annotations

import numpy as np
import pandas as pd

from kis_ai_trader.models import Market, OHLCVBar, TechnicalSummary


def _round_opt(value: float | int | None, digits: int = 2) -> float | None:
    if value is None or pd.isna(value) or not np.isfinite(float(value)):
        return None
    return round(float(value), digits)


def compute_technical_summary(
    market: Market,
    symbol: str,
    exchange: str,
    bars: list[OHLCVBar],
) -> TechnicalSummary:
    """Compute core technical indicators from daily OHLCV bars."""
    if not bars:
        return TechnicalSummary(
            market=market,
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            latest_date="",
            latest_close=0.0,
            trend_summary="일봉 데이터가 부족하여 기술적 지표를 계산할 수 없습니다.",
        )

    df = pd.DataFrame([b.model_dump() for b in bars])
    df = df.sort_values("date").reset_index(drop=True)

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    # Moving averages
    sma_5 = close.rolling(5).mean()
    sma_20 = close.rolling(20).mean()
    sma_60 = close.rolling(60).mean()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()

    # MACD (12, 26, 9)
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # RSI 14 (Wilder smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    rsi_14 = rsi_14.where(avg_loss != 0.0, 100.0)

    # Bollinger Bands (20, 2)
    bb_mid = sma_20
    bb_std = close.rolling(20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pct_b = (close - bb_lower) / bb_width

    # ATR 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # Volume ratio (current vs 20-day avg)
    vol_avg_20 = volume.rolling(20).mean()
    vol_ratio = volume.iloc[-1] / vol_avg_20.iloc[-1] if (len(df) >= 20 and vol_avg_20.iloc[-1] > 0) else None

    # Period returns
    def _ret(lookback: int) -> float | None:
        if len(close) <= lookback or close.iloc[-1 - lookback] <= 0:
            return None
        return float((close.iloc[-1] / close.iloc[-1 - lookback] - 1.0) * 100.0)

    high_20d = high.tail(20).max()
    low_20d = low.tail(20).min()

    digits = 0 if market == Market.KR else 2
    latest_close = float(close.iloc[-1])
    v_sma5 = _round_opt(sma_5.iloc[-1], digits)
    v_sma20 = _round_opt(sma_20.iloc[-1], digits)
    v_sma60 = _round_opt(sma_60.iloc[-1], digits)
    v_rsi = _round_opt(rsi_14.iloc[-1], 2)
    v_macd_hist = _round_opt(macd_hist.iloc[-1], 4 if market == Market.US else 2)
    v_bb_pct_b = _round_opt(bb_pct_b.iloc[-1], 3)

    # Concise trend narrative for Gemini & dashboard
    signals: list[str] = []
    if v_sma5 and v_sma20:
        if v_sma5 > v_sma20 and (v_sma60 is None or v_sma20 >= v_sma60):
            signals.append("이동평균선 상승 정배열")
        elif v_sma5 < v_sma20 and (v_sma60 is None or v_sma20 <= v_sma60):
            signals.append("이동평균선 하락 역배열")
        else:
            signals.append("이동평균선 혼조/횡보")
    if v_rsi is not None:
        if v_rsi >= 70:
            signals.append(f"RSI 과매수({v_rsi})")
        elif v_rsi <= 30:
            signals.append(f"RSI 과매도({v_rsi})")
        else:
            signals.append(f"RSI 중립({v_rsi})")
    if v_macd_hist is not None:
        signals.append("MACD 상승 모멘텀" if v_macd_hist > 0 else "MACD 약세 모멘텀")
    if v_bb_pct_b is not None:
        if v_bb_pct_b >= 0.9:
            signals.append("볼린저 상단 근접")
        elif v_bb_pct_b <= 0.1:
            signals.append("볼린저 하단 근접")

    return TechnicalSummary(
        market=market,
        symbol=symbol.upper(),
        exchange=exchange.upper(),
        latest_date=str(df["date"].iloc[-1]),
        latest_close=round(latest_close, digits),
        return_1d_pct=_round_opt(_ret(1), 2),
        return_5d_pct=_round_opt(_ret(5), 2),
        return_20d_pct=_round_opt(_ret(20), 2),
        sma_5=v_sma5,
        sma_20=v_sma20,
        sma_60=v_sma60,
        ema_12=_round_opt(ema_12.iloc[-1], digits),
        ema_26=_round_opt(ema_26.iloc[-1], digits),
        rsi_14=v_rsi,
        macd=_round_opt(macd_line.iloc[-1], 4 if market == Market.US else 2),
        macd_signal=_round_opt(macd_signal.iloc[-1], 4 if market == Market.US else 2),
        macd_hist=v_macd_hist,
        bb_upper=_round_opt(bb_upper.iloc[-1], digits),
        bb_mid=_round_opt(bb_mid.iloc[-1], digits),
        bb_lower=_round_opt(bb_lower.iloc[-1], digits),
        bb_pct_b=v_bb_pct_b,
        atr_14=_round_opt(atr_14.iloc[-1], digits),
        volume_ratio_20d=_round_opt(vol_ratio, 2),
        high_20d=_round_opt(high_20d, digits),
        low_20d=_round_opt(low_20d, digits),
        trend_summary=", ".join(signals) if signals else "추세 중립",
        recent_bars=bars[-10:],
    )
