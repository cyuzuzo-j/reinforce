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
    # Shares of the account the agent may hold, smallest first. Action 0 sells all, 1 holds,
    # and 2 + i moves to ``bet_sizes[i]``. The default is the all-in agent.
    bet_sizes: tuple[float, ...] = (1.0,)
    # No trade if the position is already this close to the chosen size, as a share of the
    # account. Otherwise every price move would cause a small trade and its costs.
    rebalance_band: float = 0.1
    # "linear": change in account value. It makes all-in the best bet for any edge, so sizes
    # need "log": change in log account value, which punishes large losses more.
    reward: str = "linear"
    # Floor of the account in the log reward, as a share of ``initial_cash``.
    log_floor: float = 0.01

    def __post_init__(self) -> None:
        sizes = self.bet_sizes
        if not sizes or list(sizes) != sorted(set(sizes)) or sizes[0] <= 0 or sizes[-1] > 1:
            raise ValueError(f"bet_sizes must increase within (0, 1], got {sizes}")
        if self.reward not in ("linear", "log"):
            raise ValueError(f"reward must be 'linear' or 'log', got {self.reward!r}")
        if not 0.0 <= self.rebalance_band < sizes[0]:
            raise ValueError("rebalance_band must be at least 0 and below the smallest bet size")

    @property
    def fee_rate(self) -> float:
        return self.fee_bps / 10_000.0
