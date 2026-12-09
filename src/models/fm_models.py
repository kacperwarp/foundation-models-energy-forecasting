"""Time series foundation models behind a single interface.

    m = load("chronos2", horizon=24, context=768)   # loads the model (weights from the Hugging Face cache)
    q = m.predict(contexts)                          # contexts: list of 1D arrays (history)
                                                     # q: array (n, horizon, 3) = quantiles 0.1, 0.5, 0.9

Model keys: chronos2, chronos2small, timesfm3, moirai2, ttm3, timestral. TTM returns no quantiles, so the same point forecast
is repeated in all three columns.

Covariates (chronos2, timesfm3 and timestral only): an element of `contexts` may be a dict
    {"target": history, "past_covariates": {name: array of context length},
     "future_covariates": {name: array of horizon length}}
MOIRAI-2 in the uni2ts library supports univariate forecasting only (code comment: "only support univariate forecast now";
passing covariates through forward() gave errors several times larger), and TTM r3 accepts covariates only after fine-tuning.
"""
import logging
import threading
import time

import numpy as np
import psutil
import torch

logging.disable(logging.INFO)      # the TTM libraries print a lot of INFO messages

QUANTILES = (0.1, 0.5, 0.9)        # lower bound of the 80% interval, median (point forecast), upper bound


# --- memory measurement --------------------------------------------------------------------------
def rss_mb():
    """RAM used by the whole Python process (MB)."""
    return psutil.Process().memory_info().rss / 2**20


class PeakRSS:
    """Context manager: reads process RAM every 20 ms in the background and keeps the peak (self.peak)."""
    def __enter__(self):
        self.peak, self._stop = rss_mb(), threading.Event()
        def poll():
            while not self._stop.is_set():
                self.peak = max(self.peak, rss_mb()); time.sleep(0.02)
        self._t = threading.Thread(target=poll, daemon=True); self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set(); self._t.join(); self.peak = max(self.peak, rss_mb())


def _find_modules(obj, depth=2):
    """Finds torch.nn.Module objects among the object's attributes (up to 2 levels deep)."""
    if isinstance(obj, torch.nn.Module):
        return [obj]
    found = []
    if depth and hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            found += _find_modules(v, depth - 1)
    return found


# --- common base class ---------------------------------------------------------------------------
class FoundationModel:
    key = title = repo = ""
    has_quantiles = True
    quantiles = QUANTILES          # quantiles returned by predict(); change with load(..., quantiles=...)

    def __init__(self, horizon, context):
        self.horizon, self.context = horizon, context

    def _net(self):
        """The model's main neural network (largest torch module in the object)."""
        mods = _find_modules(self.impl)
        return max(mods, key=lambda m: sum(p.numel() for p in m.parameters()))

    @property
    def n_params(self):
        return sum(p.numel() for p in self._net().parameters())

    @property
    def weights_mb(self):
        """Size of the weights in memory (number of parameters x bytes per parameter)."""
        return sum(p.numel() * p.element_size() for p in self._net().parameters()) / 2**20

    @property
    def device(self):
        return str(next(self._net().parameters()).device)

    def _idx(self, levels):
        """Column indices of the model output that correspond to the requested quantiles (default 0.1, 0.5, 0.9).
        Models return their own fixed set of quantiles (TimesFM 3.0, MOIRAI-2: 0.1-0.9 step 0.1; Timestral: 0.01-0.99),
        so we pick the columns closest to the requested levels."""
        cols = [int(np.argmin([abs(l - q) for l in levels])) for q in self.quantiles]
        assert all(abs(levels[c] - q) < 1e-6 for c, q in zip(cols, self.quantiles)), f"model has no quantiles {self.quantiles}"
        return cols


# --- Chronos-2 (Amazon) -------------------------------------------------------------------------
class Chronos2(FoundationModel):
    key, title, repo = "chronos2", "Chronos-2", "amazon/chronos-2"

    def __init__(self, horizon, context):
        super().__init__(horizon, context)
        from chronos import Chronos2Pipeline
        device = "mps" if torch.backends.mps.is_available() else "cpu"      # Mac GPU if available
        self.impl = Chronos2Pipeline.from_pretrained(self.repo, device_map=device)

    def predict(self, contexts):
        # An element is a 1D array (series only) or a dict {"target", "past_covariates", "future_covariates"} (with covariates).
        # The dict is passed unchanged, the Chronos-2 library handles it itself.
        qs, _ = self.impl.predict_quantiles([c if isinstance(c, dict) else torch.tensor(c, dtype=torch.float32) for c in contexts],
                                            prediction_length=self.horizon, quantile_levels=list(self.quantiles))
        if torch.backends.mps.is_available():
            torch.mps.synchronize()                                          # wait for the GPU to finish (fair timing)
        return np.stack([q[0].float().cpu().numpy() for q in qs])           # q[0] drops the "variates" axis


class Chronos2Small(Chronos2):
    """Smaller version of Chronos-2 (AutoGluon repository); same code, fewer parameters."""
    key, title, repo = "chronos2small", "Chronos-2 small", "autogluon/chronos-2-small"


# --- TimesFM 3.0 (Google) -----------------------------------------------------------------------
class TimesFM3(FoundationModel):
    key, title, repo = "timesfm3", "TimesFM 3.0", "google/timesfm-3.0-pytorch"

    def __init__(self, horizon, context):
        super().__init__(horizon, context)
        from timesfm3 import TimesFM3Forecaster
        self.impl = TimesFM3Forecaster.from_pretrained(self.repo, device="cpu", per_core_batch_size=32)
        self._levels = list(self.impl.config.quantiles)             # quantiles the model always computes

    def predict(self, contexts):
        # An element is a 1D array (series only) or a dict as for Chronos-2: {"target", "past_covariates", "future_covariates"}.
        # TimesFM expects covariates as one array (variables, context + horizon), so for every variable we join
        # its past (context) with its future (horizon). Variables known only in the past are passed separately.
        if not isinstance(contexts[0], dict):
            outs = self.impl.predict_batch([np.asarray(c, dtype=np.float32) for c in contexts],
                                           horizon=self.horizon, return_quantiles=True)
        else:
            targets, past_future, past_only = [], [], []
            for c in contexts:
                past, fut = c.get("past_covariates", {}), c.get("future_covariates", {})
                targets.append(np.asarray(c["target"], dtype=np.float32))
                pf = [np.concatenate([past[k], fut[k]]) for k in fut]                  # known in the past and in the future
                po = [past[k] for k in past if k not in fut]                            # known only in the past
                past_future.append(np.stack(pf).astype(np.float32) if pf else None)
                past_only.append(np.stack(po).astype(np.float32) if po else None)
            outs = self.impl.predict_batch(targets, horizon=self.horizon, return_quantiles=True,
                                           past_future_covariates=past_future if past_future[0] is not None else None,
                                           past_only_covariates=past_only if past_only[0] is not None else None)
        return np.stack([np.asarray(o.quantiles)[:self.horizon][:, self._idx(self._levels)] for o in outs])


# --- MOIRAI-2 (Salesforce) ----------------------------------------------------------------------
class Moirai2(FoundationModel):
    key, title, repo = "moirai2", "MOIRAI-2", "Salesforce/moirai-2.0-R-small"

    def __init__(self, horizon, context):
        super().__init__(horizon, context)
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
        module = Moirai2Module.from_pretrained(self.repo)
        # This model needs the forecast and context lengths already at construction time
        self.impl = Moirai2Forecast(module=module, prediction_length=horizon, context_length=context,
                                    target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        self._levels = list(module.quantile_levels)

    def predict(self, contexts):
        assert not isinstance(contexts[0], dict), "MOIRAI-2 does not support covariates here (see the module docstring)"
        out = np.asarray(self.impl.predict(past_target=[np.asarray(c, dtype=np.float32) for c in contexts]))   # (n, quantiles, hours)
        return np.transpose(out, (0, 2, 1))[:, :self.horizon][:, :, self._idx(self._levels)]


# --- TTM r3 (IBM Granite) -----------------------------------------------------------------------
class TTM3(FoundationModel):
    key, title, repo = "ttm3", "TTM r3", "ibm-granite/granite-timeseries-ttm-r3"
    has_quantiles = False
    FREQ_HOURLY = 7        # index of the "hourly" frequency in the tsfm_public frequency dictionary

    def __init__(self, horizon, context):
        super().__init__(horizon, context)
        from tsfm_public.toolkit.get_model import get_model
        # TTM has fixed windows: the library picks one of a few ready (context, horizon) variants. For horizon 24 it picks a small
        # variant with context 512, so we request horizon 48 (variant with context 1024) and keep the first `horizon` hours.
        self.impl = get_model(self.repo, context_length=context, prediction_length=max(horizon, 48), force_return="zeropad").eval()
        self.context = self.impl.config.context_length          # actual context of the selected variant

    def predict(self, contexts):
        assert not isinstance(contexts[0], dict), "TTM r3 does not accept covariates without fine-tuning"
        L = self.context
        x = np.stack([np.pad(np.asarray(c, dtype=np.float32), (max(0, L - len(c)), 0), mode="edge")[-L:] for c in contexts])
        x = torch.from_numpy(x)[:, :, None]                       # shape (n, time, 1 channel)
        with torch.no_grad():
            out = self.impl(past_values=x, freq_token=torch.full((len(x),), self.FREQ_HOURLY, dtype=torch.long)).prediction_outputs
        out = out[:, :self.horizon, 0].numpy()                    # the model has its own horizon (e.g. 48), keep the first hours
        return np.repeat(out[:, :, None], len(self.quantiles), axis=2)   # no quantiles: the same forecast in every column


# --- Timestral (Mistral AI) ---------------------------------------------------------------------
class Timestral(FoundationModel):
    key, title, repo = "timestral", "Timestral", "mistralai/Timestral-209M"

    def __init__(self, horizon, context):
        super().__init__(horizon, context)
        from timestral import TimestralForecaster
        self.impl = TimestralForecaster.from_pretrained(self.repo, device="cpu")      # the model also runs on CPU

    def predict(self, contexts):
        # An element is a 1D array (series only) or a dict as for Chronos-2: {"target", "past_covariates", "future_covariates"}.
        # Timestral expects arrays (series, variables, time): variables also known in the future as `known_covariates`
        # (context + horizon), and variables known only in the past as `past_covariates` (context).
        first = contexts[0]
        target = np.stack([np.asarray(c["target"] if isinstance(c, dict) else c, dtype=np.float32) for c in contexts])[:, None, :]
        kw = {}
        if isinstance(first, dict):
            known_keys = list(first["future_covariates"])
            past_keys = [k for k in first["past_covariates"] if k not in known_keys]
            if known_keys:
                kw["known_covariates"] = np.stack([np.stack([np.concatenate([c["past_covariates"][k], c["future_covariates"][k]])
                                                             for k in known_keys]) for c in contexts]).astype(np.float32)
            if past_keys:
                kw["past_covariates"] = np.stack([np.stack([c["past_covariates"][k] for k in past_keys])
                                                  for c in contexts]).astype(np.float32)
        out = self.impl.forecast(target, prediction_length=self.horizon, **kw)
        levels = list(out.quantile_levels)
        q = np.asarray(out.quantiles)[:, 0]                                  # (series, horizon, quantiles); drop the "variates" axis
        return q[:, :self.horizon][:, :, self._idx(levels)]


MODELS = {c.key: c for c in (Chronos2, Chronos2Small, TimesFM3, Moirai2, TTM3, Timestral)}


def load(key, horizon, context, quantiles=QUANTILES):
    """Creates a model. `quantiles` = quantiles returned by predict(), e.g. (0.1, 0.2, ..., 0.9) for CRPS evaluation."""
    m = MODELS[key](horizon, context)
    m.quantiles = tuple(quantiles)
    return m
