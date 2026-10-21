"""
Phase 4a, step 0: the stop rule on the train loss (owner, the project log, 11.10 evening) -- not by spikes (the per-step train loss of a stream
with four classes of exposures is noisy by itself): the moving average of the train loss over `window` steps above its own minimum over
the run by `margin` nats for `patience` consecutive steps -- stop; NaN -- stop; single spikes -- the log only.
"""

from __future__ import annotations

import math
from collections import deque


class MovingAverageDivergence:
    def __init__(self, window=20, margin=0.3, patience=50):
        self.window, self.margin, self.patience = window, margin, patience
        self.buf = deque(maxlen=window)
        self.best = math.inf
        self.over = 0

    def update(self, loss):
        """ -> None to continue, or the reason to stop """
        if not math.isfinite(loss):
            return f'NaN / inf train loss {loss}'
        self.buf.append(loss)
        if len(self.buf) < self.window:
            return None
        ma = sum(self.buf) / self.window
        self.best = min(self.best, ma)
        self.over = self.over + 1 if ma > self.best + self.margin else 0
        if self.over >= self.patience:
            return (f'moving average of {self.window} steps {ma:.4f} above its minimum {self.best:.4f} by > {self.margin} nat '
                    f'for {self.patience} steps')
        return None
