-- Explicit service_role policies (keeps anon and authenticated completely denied)
CREATE POLICY "service_role_full_access_watchlist" ON public.watchlist
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_role_full_access_agent_runs" ON public.agent_runs
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_role_full_access_ai_decisions" ON public.ai_decisions
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_role_full_access_orders" ON public.orders
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_role_full_access_portfolio_snapshots" ON public.portfolio_snapshots
    FOR ALL TO service_role USING (true) WITH CHECK (true);

CREATE POLICY "service_role_full_access_bot_state" ON public.bot_state
    FOR ALL TO service_role USING (true) WITH CHECK (true);
