-- Simple Swing A columns: 1d return, MA20, 20d return, and MA alignment (close > MA20 > MA60)
-- Keep existing atr_14 column intact for historical snapshot compatibility.
ALTER TABLE public.watchlist_ma60_snapshots
    ADD COLUMN IF NOT EXISTS return_1d_pct DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS ma20 DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS return_20d_pct DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS is_aligned BOOLEAN;
