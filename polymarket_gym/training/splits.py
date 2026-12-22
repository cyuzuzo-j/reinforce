from __future__ import annotations

import logging

from polymarket_gym.config import EnvConfig
from polymarket_gym.data import MarketLoader

logger = logging.getLogger(__name__)


def chronological_split(
    loader: MarketLoader,
    cfg: EnvConfig,
    eval_frac: float = 0.2,
) -> tuple[list[str], list[str]]:
    """Split markets into (train, eval) that never overlap in calendar time.

    Eval is the ``eval_frac`` of markets that *start* trading last. A market is
    kept for training only if it had ended, and stopped trading, before the first
    eval market opened. Markets that straddle that moment are dropped: training on
    them would use prices and outcomes from the evaluation period.
    """
    if not 0.0 < eval_frac < 1.0:
        raise ValueError(f"eval_frac must be in (0,1), got {eval_frac}")

    ids = loader.eligible_market_ids(cfg)
    if not ids:
        raise RuntimeError("no eligible markets in loader")

    spans = {}
    for mid in ids:
        first, last = loader.trade_span(mid)
        spans[mid] = (first, max(last, loader.load_meta(mid)["end_date"]))

    n_eval = max(1, int(round(len(ids) * eval_frac)))
    by_start = sorted(ids, key=lambda m: spans[m][0])
    eval_ids = by_start[-n_eval:]
    cutoff = spans[eval_ids[0]][0]
    train_ids = sorted(
        (m for m in by_start[:-n_eval] if spans[m][1] <= cutoff), key=lambda m: spans[m][1]
    )
    purged = len(ids) - n_eval - len(train_ids)
    logger.info("split at %s: %d train, %d eval, %d purged for overlap",
                cutoff, len(train_ids), n_eval, purged)
    if not train_ids:
        raise RuntimeError(
            f"split leaves no train markets (n={len(ids)}, eval_frac={eval_frac}, "
            f"purged={purged})"
        )
    return train_ids, eval_ids
