"""WindFM wrapper (https://github.com/shiyu-coder/WindFM, MIT): a small foundation model for wind power.

The model code is not a pip package: clone it into external/WindFM. Weights: NeoQuasar/WindFM(-Tokenizer) on Hugging Face.
WindFM takes only the history of 6 variables and samples their future, so it cannot use weather forecasts.
predict() does the same as WindFMPredictor.predict from the repository, but for many windows at once.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "WindFM"))
from model import WindFM, WindFMTokenizer                               # noqa: E402  (code from the WindFM repository)
from model.windfm import auto_regressive_inference, calc_time_stamps    # noqa: E402

FEATURES = ["wind_speed", "wind_direction", "power", "density", "temperature", "pressure"]   # order required by the model
MAX_CONTEXT = 512                                                       # longest history the model works with (hours)


def load(device=None):
    """Tokenizer and model (weights are downloaded on first use into the Hugging Face cache, about 30 MB)."""
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = WindFMTokenizer.from_pretrained("NeoQuasar/WindFM-Tokenizer").to(device).eval()
    model = WindFM.from_pretrained("NeoQuasar/WindFM").to(device).eval()
    return tok, model, device


def predict(tok, model, device, windows, times, horizon, samples=20, quantiles=(0.1, 0.5, 0.9), batch=8, clip=5, seed=0):
    """windows: list of arrays (MAX_CONTEXT, 6) in FEATURES order; times: list of DatetimeIndex (UTC) of length MAX_CONTEXT + horizon.
    Returns an array (number of windows, horizon, len(quantiles)) with power quantiles."""
    torch.manual_seed(seed)
    out = []
    for s in range(0, len(windows), batch):
        x = np.stack(windows[s:s + batch]).astype(np.float32)                         # (B, L, 6)
        mean, std = x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True) + 1e-6
        xn = np.clip((x - mean) / std, -clip, clip)
        st = [calc_time_stamps(pd.Series(t)).to_numpy(np.float32) for t in times[s:s + batch]]
        xs = np.stack([a[:x.shape[1]] for a in st]); ys = np.stack([a[x.shape[1]:] for a in st])
        with torch.no_grad():
            p = auto_regressive_inference(tok, model, torch.from_numpy(xn).to(device), torch.from_numpy(xs).to(device),
                                          torch.from_numpy(ys).to(device), MAX_CONTEXT, horizon, clip, T=1.0, top_k=0, top_p=0.99,
                                          sample_count=samples)                       # (B, S, L', 6), normalized
        p = p[:, :, -horizon:, 2] * std[:, None, 0, 2:3] + mean[:, None, 0, 2:3]       # power in MW: (B, S, horizon)
        out.append(np.stack([np.quantile(p, q, axis=1) for q in quantiles], axis=-1))
    return np.concatenate(out)
