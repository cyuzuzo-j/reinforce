from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from polymarket_gym.config import EnvConfig
from polymarket_gym.feed import Bar


@dataclass(frozen=True)
class FillResult:
    fill_price: float
    tokens_delta: float
    cash_delta: float
    fee_paid: float

    @classmethod
    def noop(cls) -> "FillResult":
        return cls(fill_price=0.0, tokens_delta=0.0, cash_delta=0.0, fee_paid=0.0)


@runtime_checkable
class ExecutionVenue(Protocol):
    def submit(
        self,
        action: int,
        next_bar: Bar,
        position_tokens: float,
        cash: float,
        cfg: EnvConfig,
    ) -> FillResult: ...


class SimulatedVenue:
    """Fills the agent's order at next-bar open ± half_spread ± fee_bps.

    Moves to the share of the account that the action stands for, see ``EnvConfig.bet_sizes``.
    With ``cfg.fill_idle_bars=False`` an order is dropped
    when the next bar had no trades, because its open is only a carried-forward price.
    """

    def submit(
        self,
        action: int,
        next_bar: Bar,
        position_tokens: float,
        cash: float,
        cfg: EnvConfig,
    ) -> FillResult:
        if not cfg.fill_idle_bars and next_bar.n_trades == 0:
            return FillResult.noop()
        if action == 0:
            return self._sell(position_tokens, next_bar, cfg)
        if action == 1:
            return FillResult.noop()
        held = position_tokens * next_bar.open
        account = cash + held
        gap = cfg.bet_sizes[action - 2] * account - held
        if abs(gap) <= cfg.rebalance_band * account:
            return FillResult.noop()
        if gap > 0:
            return self._buy(min(gap, cash), next_bar, cfg)
        return self._sell(-gap / next_bar.open, next_bar, cfg)

    @staticmethod
    def _buy(spend: float, next_bar: Bar, cfg: EnvConfig) -> FillResult:
        """Spend ``spend`` of cash, costs included."""
        if spend <= 0.0:
            return FillResult.noop()
        fill_price = min(next_bar.open + cfg.half_spread, 1.0) * (1.0 + cfg.fee_rate)
        return FillResult(fill_price=fill_price, tokens_delta=spend / fill_price,
                          cash_delta=-spend, fee_paid=spend * cfg.fee_rate / (1.0 + cfg.fee_rate))

    @staticmethod
    def _sell(tokens: float, next_bar: Bar, cfg: EnvConfig) -> FillResult:
        if tokens <= 0.0:
            return FillResult.noop()
        bid = max(next_bar.open - cfg.half_spread, 0.0)
        proceeds = tokens * bid * (1.0 - cfg.fee_rate)
        return FillResult(fill_price=bid * (1.0 - cfg.fee_rate), tokens_delta=-tokens,
                          cash_delta=proceeds, fee_paid=tokens * bid - proceeds)


class PolymarketCLOBVenue:
    """Placeholder for a live CLOB execution venue.

    A real implementation would:
      - translate the discrete action into a CLOB order (market or aggressive limit)
      - submit via Polymarket's REST API with idempotency keys
      - poll for fills, compute realized avg fill price and fees
      - return a `FillResult` populated with the actual fills

    Because `FillResult` already carries the realized fill price and fee_paid,
    the env's reward math is unchanged when this replaces `SimulatedVenue`.
    """

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def submit(
        self,
        action: int,
        next_bar: Bar,
        position_tokens: float,
        cash: float,
        cfg: EnvConfig,
    ) -> FillResult:
        raise NotImplementedError("PolymarketCLOBVenue is a v1 stub")
