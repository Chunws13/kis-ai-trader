-- Single-row deterministic risk guardrails table managed in Supabase
CREATE TABLE IF NOT EXISTS public.risk_config (
    id INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    max_order_amount_krw DOUBLE PRECISION NOT NULL DEFAULT 500000 CHECK (max_order_amount_krw > 0),
    max_order_amount_usd DOUBLE PRECISION NOT NULL DEFAULT 400 CHECK (max_order_amount_usd > 0),
    max_position_weight_pct DOUBLE PRECISION NOT NULL DEFAULT 20 CHECK (max_position_weight_pct > 0 AND max_position_weight_pct <= 100),
    max_open_positions_per_market INTEGER NOT NULL DEFAULT 5 CHECK (max_open_positions_per_market >= 1 AND max_open_positions_per_market <= 50),
    max_daily_loss_pct DOUBLE PRECISION NOT NULL DEFAULT 3 CHECK (max_daily_loss_pct > 0 AND max_daily_loss_pct <= 50),
    max_daily_orders INTEGER NOT NULL DEFAULT 10 CHECK (max_daily_orders >= 1 AND max_daily_orders <= 200),
    order_cooldown_minutes INTEGER NOT NULL DEFAULT 30 CHECK (order_cooldown_minutes >= 0 AND order_cooldown_minutes <= 1440),
    min_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.65 CHECK (min_confidence >= 0 AND min_confidence <= 1),
    us_market_slippage_pct DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (us_market_slippage_pct >= 0 AND us_market_slippage_pct <= 5),
    allow_off_hours_execution BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO public.risk_config (id) VALUES (1) ON CONFLICT (id) DO NOTHING;

ALTER TABLE public.risk_config ENABLE ROW LEVEL SECURITY;

CREATE POLICY "service_role_full_access_risk_config" ON public.risk_config
    FOR ALL TO service_role USING (true) WITH CHECK (true);
