-- Simple Swing A 3-tier status: ENTRY_ALLOWED / HOLD_ONLY / WATCH / UNKNOWN
-- Keep existing ma60_status and ma60_gap_pct columns intact for compatibility and momentum reference.
ALTER TABLE public.watchlist_ma60_snapshots
    ADD COLUMN IF NOT EXISTS swing_status TEXT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'watchlist_ma60_snapshots_swing_status_check'
    ) THEN
        ALTER TABLE public.watchlist_ma60_snapshots
            ADD CONSTRAINT watchlist_ma60_snapshots_swing_status_check
            CHECK (swing_status IN ('ENTRY_ALLOWED', 'HOLD_ONLY', 'WATCH', 'UNKNOWN'));
    END IF;
END $$;

UPDATE public.watchlist_ma60_snapshots
SET swing_status = CASE
    WHEN close_price IS NULL OR close_price <= 0 OR ma20 IS NULL OR ma20 <= 0 THEN 'UNKNOWN'
    WHEN close_price <= ma20 THEN 'WATCH'
    WHEN ma60 IS NULL OR ma60 <= 0 THEN 'UNKNOWN'
    WHEN ma20 > ma60 THEN 'ENTRY_ALLOWED'
    ELSE 'HOLD_ONLY'
END
WHERE swing_status IS NULL;
