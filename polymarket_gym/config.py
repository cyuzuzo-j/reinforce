from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    bar_size: str = "1h"
    lookback: int = 32
    # lookback + 1: the episode starts at bar ``lookback``, so asking for more would
    # select markets on how long they survive after that, which is unknown live.
    min_bars_per_episode: int = 33
    initial_cash: float = 1_000.0
    fee_bps: float = 10.0
    max_episode_steps: int | None = None
    terminal_settlement: bool = True
    invalid_action_penalty: float = 0.0
    price_eps: float = 1e-6
    seed: int | None = None
    extra_features: tuple[str, ...] = ()
    # Stricter fills, both off by default. ``half_spread`` is in price units and is
    # paid on every fill; ``fill_idle_bars=False`` rejects orders in bars with no trade.
    half_spread: float = 0.0
    fill_idle_bars: bool = True

    @property
    def fee_rate(self) -> float:
        return self.fee_bps / 10_000.0
