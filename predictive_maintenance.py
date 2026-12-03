# %% [markdown]
# # Predictive Maintenance & Anomaly Diagnosis on NASA C-MAPSS Turbofan Telemetry
#
# **Goal.** Estimate the remaining useful life (RUL) of turbofan engines from multi-sensor run-to-failure telemetry,
# raise early anomaly warnings, and explain *which sensors / components* drive each alert.
#
# | Pillar | What this notebook does |
# |---|---|
# | **A. Evaluation & temporal CV** | Constant-channel removal, causal rolling-window features, sliding-window sequence generator, rolling-origin (forward-chaining, engine-grouped) CV, leakage demonstration, RMSE + asymmetric NASA/PHM08 score |
# | **B. Analysis & latent diagnostics** | Random Forest / LightGBM vs LSTM-Attention / GRU / TCN; supervised vs unsupervised early warning; LSTM latent + autoencoder bottleneck visualised with UMAP / t-SNE; unsupervised fault-mode discovery on FD003; noise / packet-loss / dead-sensor stress tests |
# | **C. Interpretation & RCA** | Integrated Gradients + attention weights, TreeSHAP cross-check, single-engine RUL trajectory with detection cycle, automatically generated maintenance playbook |
#
# **Data.** `data/train_FD001.txt`, `data/test_FD001.txt`, `data/RUL_FD001.txt` (100 train / 100 test engines, one operating
# condition, one fault mode: HPC degradation). FD003 (two fault modes) is used only for the fault-mode clustering experiment.
#
# Run top-to-bottom. Figures go to `figures/`, tables and metrics to `results/`. Set the environment variable `PM_FAST=1` for a quick smoke run.

# %% [markdown]
# ## 0. Setup & configuration

# %%
import os
import json
import time
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

try:  # inline figures inside Jupyter, headless backend when run as a plain script
    get_ipython  # noqa: F821
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, silhouette_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import torch
import torch.nn as nn
import umap

warnings.filterwarnings("ignore")

SEED = 42
FAST = os.environ.get("PM_FAST", "0") == "1"


def set_seed(seed: int = SEED) -> None:
    """Seed every RNG used in the notebook so results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR, FIG_DIR, RES_DIR = Path("data"), Path("figures"), Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

CFG = {
    "fd": "FD001",
    "rul_cap": 125,              # piece-wise linear RUL target: flat at 125 while the engine is healthy
    "win": 30,                   # sliding-window length (cycles) for sequence models and the autoencoder
    "roll_windows": (5, 10, 20), # rolling aggregation windows for tabular features
    "warn_horizon": 30,          # binary early-warning label: RUL <= 30 cycles
    "epochs": 8 if FAST else 60,
    "patience": 3 if FAST else 10,
    "batch": 256,
    "lr": 2e-3,
    "n_folds": 4,
    "cuts_per_engine": 5,        # random truncation points per validation engine (mimics the test set)
    "noise_seeds": 1 if FAST else 3,
}
RESULTS = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()}}
T0 = time.time()

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"RandomForest": "#8c8c8c", "LightGBM": "#b07aa1", "LSTM-Attn": "#1f77b4", "GRU": "#2ca02c", "TCN": "#ff7f0e"}
STAGE_COLORS = {"Healthy": "#2ca02c", "Degrading": "#ff7f0e", "Critical": "#d62728"}


def savefig(name: str) -> None:
    """Save the current figure to figures/<name>.png and display (notebook) or close (script)."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show() if IN_NOTEBOOK else plt.close()


print(f"torch {torch.__version__} | device={DEVICE} | FAST={FAST}")

# %% [markdown]
# ## 1. Data loading & RUL labelling
# Training engines run to failure, so `RUL_true = last_cycle - cycle`. Test engines stop early; their true RUL at every cycle is
# `RUL_file + (last_cycle - cycle)`. The regression target is clipped at 125 cycles (a standard piece-wise linear target: early-life
# degradation is not observable in the sensors, so asking a model to tell RUL 300 from RUL 200 only adds noise).

# %%
COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]

# Sensor symbol, description and the engine module it instruments (used by the maintenance playbook).
SENSOR_INFO = {
    "s1": ("T2", "Fan inlet temperature", "Fan"),
    "s2": ("T24", "LPC outlet temperature", "LPC"),
    "s3": ("T30", "HPC outlet temperature", "HPC / core"),
    "s4": ("T50", "LPT outlet temperature", "LPT"),
    "s5": ("P2", "Fan inlet pressure", "Fan"),
    "s6": ("P15", "Bypass-duct pressure", "Fan"),
    "s7": ("P30", "HPC outlet total pressure", "HPC / core"),
    "s8": ("Nf", "Physical fan speed", "Fan"),
    "s9": ("Nc", "Physical core speed", "HPC / core"),
    "s10": ("epr", "Engine pressure ratio", "Engine"),
    "s11": ("Ps30", "HPC outlet static pressure", "HPC / core"),
    "s12": ("phi", "Fuel flow / Ps30", "Combustor / fuel"),
    "s13": ("NRf", "Corrected fan speed", "Fan"),
    "s14": ("NRc", "Corrected core speed", "HPC / core"),
    "s15": ("BPR", "Bypass ratio", "Fan"),
    "s16": ("farB", "Burner fuel-air ratio", "Combustor / fuel"),
    "s17": ("htBleed", "Bleed enthalpy", "Bleed system"),
    "s18": ("Nf_dmd", "Demanded fan speed", "Fan"),
    "s19": ("PCNfR_dmd", "Demanded corrected fan speed", "Fan"),
    "s20": ("W31", "HPT coolant bleed", "HPT"),
    "s21": ("W32", "LPT coolant bleed", "LPT"),
}


def slabel(s: str) -> str:
    return f"{SENSOR_INFO[s][0]} ({s})"


def read_cmapss(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")  # trailing whitespace creates empty columns
    df.columns = COLS
    return df


def load_subset(fd: str, cap: int):
    """Load one C-MAPSS sub-dataset and attach true (uncapped) and capped RUL labels."""
    train = read_cmapss(DATA_DIR / f"train_{fd}.txt")
    test = read_cmapss(DATA_DIR / f"test_{fd}.txt")
    rul_end = pd.read_csv(DATA_DIR / f"RUL_{fd}.txt", sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    train["RUL_true"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    test_last = test.groupby("unit")["cycle"].transform("max")
    test["RUL_true"] = rul_end[test["unit"].to_numpy() - 1] + (test_last - test["cycle"])
    for d in (train, test):
        d["RUL"] = d["RUL_true"].clip(upper=cap)
    return train.sort_values(["unit", "cycle"]).reset_index(drop=True), test.sort_values(["unit", "cycle"]).reset_index(drop=True)


def health_stage(rul_true) -> np.ndarray:
    rul_true = np.asarray(rul_true)
    return np.select([rul_true > 125, rul_true > 30], ["Healthy", "Degrading"], "Critical")


CAP, W = CFG["rul_cap"], CFG["win"]
train, test = load_subset(CFG["fd"], CAP)
life = train.groupby("unit")["cycle"].max()
print(f"train: {train.shape}, {train.unit.nunique()} engines | test: {test.shape}, {test.unit.nunique()} engines")
print(f"engine life (cycles): min={life.min()}, median={life.median():.0f}, max={life.max()}")
print(f"test trajectory length: min={test.groupby('unit').cycle.max().min()}, true RUL at cut: "
      f"{test.groupby('unit').RUL_true.min().min()}-{test.groupby('unit').RUL_true.min().max()}")
RESULTS["data"] = {"train_rows": len(train), "test_rows": len(test), "life_min": int(life.min()),
                   "life_median": float(life.median()), "life_max": int(life.max())}

# %% [markdown]
# ## 2. Telemetry hygiene: constant channels and sensor noise
# A channel is dropped when it is constant / binary-quantised (≤ 2 distinct values, e.g. s6 toggling between 21.60 and 21.61) or carries
# no degradation information (|corr with RUL| < 0.02). The three operating settings fall in the second group: FD001 has one operating
# condition, so they are pure control jitter. Relative std is deliberately *not* used: Nf (s8) varies by only 0.003 % around 2388 rpm,
# yet is strongly correlated with RUL (r = −0.62).
# Measurement noise is handled by causal rolling statistics (tabular models) and learned temporal filters (sequence models).

# %%
def channel_report(df: pd.DataFrame, cols, corr_tol: float = 0.02) -> pd.DataFrame:
    st = pd.DataFrame({
        "mean": df[cols].mean(), "std": df[cols].std(), "nunique": df[cols].nunique(),
    })
    st["rel_std"] = st["std"] / st["mean"].abs().clip(lower=1e-9)
    st["corr_RUL"] = df[cols].corrwith(df["RUL"])
    # rel_std is reported for information only: sensors such as Nf (s8) sit at ~2388 rpm with a tiny but highly informative spread.
    st["drop"] = (st["nunique"] <= 2) | (st["std"] < 1e-8) | (st["corr_RUL"].abs().fillna(0) < corr_tol)
    return st


chan = channel_report(train, COLS[2:])
SENSORS = [c for c in chan.index[~chan["drop"]] if c.startswith("s")]
print("dropped channels:", chan.index[chan["drop"]].tolist())
print("kept sensors   :", [slabel(s) for s in SENSORS])
display(chan.round(4)) if IN_NOTEBOOK else print(chan.round(4))
RESULTS["channels"] = {"dropped": chan.index[chan["drop"]].tolist(), "kept": SENSORS}

# Degradation trends of every kept sensor, all 100 engines, aligned at failure.
fig, axes = plt.subplots(2, 7, figsize=(22, 6), sharex=True)
for ax, s in zip(axes.ravel(), SENSORS):
    for u, g in train.groupby("unit"):
        ax.plot(-g["RUL_true"], g[s], lw=0.4, alpha=0.35, color="#1f77b4")
    sm = train.groupby("RUL_true")[s].mean().rolling(9, center=True, min_periods=1).mean()
    ax.plot(-sm.index, sm.values, color="k", lw=1.6)
    ax.set_title(f"{slabel(s)}  r={chan.loc[s, 'corr_RUL']:.2f}", fontsize=10)
    ax.set_xlim(-300, 0)
for ax in axes[1]:
    ax.set_xlabel("cycles before failure")
fig.suptitle("FD001 sensor trajectories aligned at failure (black = fleet mean)", y=1.02)
savefig("01_sensor_trajectories")

# %% [markdown]
# ## 3. Feature engineering (causal rolling windows) and sliding-window generator
# Every feature at cycle *t* uses only cycles ≤ *t* of the same engine (trailing windows), so a prediction made on a full trajectory at
# cycle *t* is identical to one made on a trajectory truncated at *t* — this is what lets us evaluate random truncation points without
# re-running the model, and guarantees no look-ahead leakage.
#
# * **Tabular features (RF / LightGBM)**: raw value, rolling mean & std over 5/10/20 cycles, EWMA (span 10), rolling OLS slope over
#   10 and 20 cycles, plus the cycle counter → 14 × 10 + 1 = 141 features.
# * **Sequence tensors (LSTM / GRU / TCN / AE)**: z-scored sensors in windows of 30 cycles ending at each cycle; the first cycles of each
#   engine are left-padded by repeating the first observation, so a prediction exists from cycle 1.
# * **Scaling**: the `StandardScaler` is fitted inside each training fold only.

# %%
def _group_roll_mean(frame: pd.DataFrame, units: np.ndarray, w: int, min_periods: int) -> pd.DataFrame:
    f = frame.copy()
    f["_u"] = units
    r = f.groupby("_u", sort=False).rolling(w, min_periods=min_periods).mean()
    return r.reset_index(level=0, drop=True).sort_index().drop(columns="_u", errors="ignore")


def engineer_features(df: pd.DataFrame, sensors, windows=CFG["roll_windows"], ewm_span: int = 10,
                      slope_windows=(10, 20)) -> pd.DataFrame:
    """Causal per-engine rolling features. Returns id/label columns + features (sorted by unit, cycle)."""
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    units = df["unit"].to_numpy()
    g = df.groupby("unit", sort=False)[sensors]
    parts = [df[["unit", "cycle", "RUL", "RUL_true"]], df[sensors]]
    for w in windows:
        parts.append(g.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).sort_index().add_suffix(f"_mean{w}"))
        parts.append(g.rolling(w, min_periods=2).std().reset_index(level=0, drop=True).sort_index().fillna(0).add_suffix(f"_std{w}"))
    parts.append(g.ewm(span=ewm_span, adjust=False).mean().reset_index(level=0, drop=True).sort_index().add_suffix("_ewm"))
    # Rolling least-squares slope: cov(t, x) / var(t) computed from rolling means (vectorised).
    t = df.groupby("unit").cumcount().astype(float).to_numpy()
    X = df[sensors].astype(float)
    T = pd.DataFrame(np.repeat(t[:, None], len(sensors), 1), columns=sensors)
    for w in slope_windows:
        Et, Ex = _group_roll_mean(T, units, w, 3), _group_roll_mean(X, units, w, 3)
        Etx, Ett = _group_roll_mean(X.mul(t, axis=0), units, w, 3), _group_roll_mean(T * T, units, w, 3)
        parts.append(((Etx - Et * Ex) / (Ett - Et ** 2)).fillna(0).add_suffix(f"_slope{w}"))
    return pd.concat(parts, axis=1)


def unit_windows(a: np.ndarray, w: int) -> np.ndarray:
    """All length-w windows of a (T, F) array, one ending at every cycle (left-padded with the first row)."""
    a = np.vstack([np.repeat(a[:1], w - 1, axis=0), a])
    return sliding_window_view(a, (w, a.shape[1]))[:, 0]


def build_windows(df: pd.DataFrame, sensors, w: int, scaler: StandardScaler, last_only: bool = False):
    """Sliding-window generator -> X (N, w, F) float32 and a meta frame (unit, cycle, RUL, RUL_true)."""
    xs, metas = [], []
    for _, g in df.groupby("unit", sort=True):
        a = scaler.transform(g[sensors].to_numpy(np.float64)).astype(np.float32)
        win = unit_windows(a, w)
        m = g[["unit", "cycle", "RUL", "RUL_true"]].reset_index(drop=True)
        if last_only:
            win, m = win[-1:], m.iloc[-1:]
        xs.append(win)
        metas.append(m)
    return np.ascontiguousarray(np.concatenate(xs)), pd.concat(metas, ignore_index=True)


t = time.time()
F_train = engineer_features(train, SENSORS)
TAB_COLS = [c for c in F_train.columns if c not in ("unit", "RUL", "RUL_true")]
print(f"tabular feature matrix: {F_train.shape[0]} rows x {len(TAB_COLS)} features ({time.time() - t:.1f}s)")
_sc = StandardScaler().fit(train[SENSORS])
_X, _m = build_windows(train, SENSORS, W, _sc)
print(f"sequence tensor: {_X.shape} (windows, time, sensors)")

# Visual check: raw vs causal rolling mean for one noisy sensor.
g1 = F_train[F_train.unit == 1]
plt.figure(figsize=(9, 3))
plt.plot(g1.cycle, g1["s11"], lw=0.8, alpha=0.6, label="raw Ps30 (s11)")
plt.plot(g1.cycle, g1["s11_mean10"], lw=2, label="trailing mean (10)")
plt.plot(g1.cycle, g1["s11_ewm"], lw=1.5, ls="--", label="EWMA (span 10)")
plt.xlabel("cycle"); plt.legend(); plt.title("Engine 1: causal de-noising of a raw sensor stream")
savefig("02_denoising_example")

# %% [markdown]
# ## 4. Operational metrics
# * **RMSE** in cycles.
# * **Asymmetric NASA/PHM08 score** with error *d = predicted − true*:
#   `s = exp(−d/13) − 1` if *d* < 0 (early, wasteful but safe) and `s = exp(d/10) − 1` if *d* ≥ 0 (late, the engine may fail before the
#   predicted date). Lower is better; a 20-cycle late prediction costs 6.4 vs 3.7 for 20 cycles early, and the gap grows exponentially.
# * **Late fraction**: share of predictions that over-estimate RUL.

# %%
def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def phm_score(y, p, a_early: float = 13.0, a_late: float = 10.0) -> np.ndarray:
    """Per-sample asymmetric score; late predictions (p > y) are penalised exponentially harder."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return np.where(d < 0, np.exp(-d / a_early) - 1, np.exp(d / a_late) - 1)


def evaluate(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    s = phm_score(y, p)
    return {"RMSE": rmse(y, p), "MAE": float(np.mean(np.abs(p - y))), "Score": float(s.sum()),
            "Score_mean": float(s.mean()), "late_frac": float(np.mean(p > y))}


d = np.linspace(-50, 50, 201)
plt.figure(figsize=(6, 3.2))
plt.plot(d, phm_score(0, d), color="k")
plt.plot(d, d ** 2 / 100, ls="--", color="gray", label="symmetric (MSE/100)")
plt.axvline(0, color="gray", lw=0.8)
plt.fill_between(d, 0, phm_score(0, d), where=d > 0, color="#d62728", alpha=0.15, label="late: missed failure risk")
plt.fill_between(d, 0, phm_score(0, d), where=d < 0, color="#2ca02c", alpha=0.15, label="early: wasted life")
plt.xlabel("prediction error d = predicted − true RUL (cycles)"); plt.ylabel("penalty"); plt.ylim(0, 40); plt.legend(fontsize=8)
plt.title("Asymmetric PHM08 scoring function")
savefig("03_asymmetric_score")

# %% [markdown]
# ## 5. Model zoo
# **Tabular baselines** on the 141 rolling features: Random Forest and LightGBM (gradient boosting).
# **Temporal sequence models** on 30 × 14 windows: LSTM with additive attention (attention weights are exported for interpretation),
# GRU, and a causal dilated Temporal Convolutional Network (receptive field 61 cycles ≥ window).
# Sequence models predict RUL/125, are trained with Adam + early stopping on an *inner* hold-out of the most recent 15 % of the
# training-fold engines (never on the validation fold), and support an asymmetric loss that up-weights late errors.

# %%
class LSTMAttention(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, layers: int = 2, drop: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=drop)
        self.score = nn.Sequential(nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Sequential(nn.Linear(2 * hidden, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def _encode(self, x):
        H, _ = self.lstm(x)                                       # (B, T, h)
        a = torch.softmax(self.score(H).squeeze(-1), dim=1)       # attention over time (B, T)
        ctx = torch.bmm(a.unsqueeze(1), H).squeeze(1)             # attended context (B, h)
        return torch.cat([ctx, H[:, -1]], dim=1), a               # latent = [context, last hidden state]

    def forward(self, x):
        return self.head(self._encode(x)[0]).squeeze(-1)

    def embed(self, x):
        return self._encode(x)[0]

    def attention(self, x):
        return self._encode(x)[1]


class GRUNet(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, layers: int = 2, drop: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, layers, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def embed(self, x):
        return self.gru(x)[0][:, -1]

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


class TemporalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, dilation: int, drop: float):
        super().__init__()
        pad = (k - 1) * dilation  # left padding only -> causal convolution
        self.net = nn.Sequential(
            nn.ConstantPad1d((pad, 0), 0.0), nn.Conv1d(c_in, c_out, k, dilation=dilation), nn.ReLU(), nn.Dropout(drop),
            nn.ConstantPad1d((pad, 0), 0.0), nn.Conv1d(c_out, c_out, k, dilation=dilation), nn.ReLU(), nn.Dropout(drop))
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return torch.relu(self.net(x) + self.down(x))


class TCN(nn.Module):
    def __init__(self, n_in: int, channels: int = 32, k: int = 3, dilations=(1, 2, 4, 8), drop: float = 0.1):
        super().__init__()
        blocks, c = [], n_in
        for d_ in dilations:
            blocks.append(TemporalBlock(c, channels, k, d_, drop))
            c = channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(channels, 32), nn.ReLU(), nn.Linear(32, 1))

    def embed(self, x):
        return self.tcn(x.transpose(1, 2))[:, :, -1]

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


def torch_apply(fn, X: np.ndarray, bs: int = 2048) -> np.ndarray:
    """Run a model method batch-wise without gradients."""
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(fn(torch.from_numpy(X[i:i + bs]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out)


def noise_dropout_augment(xb, max_sigma: float = 1.0, max_drop: float = 0.3):
    """Training-time corruption: per-sample Gaussian noise level and packet drop-out filled with the previous value."""
    b = xb.shape[0]
    sigma = torch.rand(b, 1, 1, device=xb.device) * max_sigma
    xb = xb + sigma * torch.randn_like(xb)
    p = torch.rand(b, 1, 1, device=xb.device) * max_drop
    drop = torch.rand_like(xb) < p
    prev = torch.cat([xb[:, :1], xb[:, :-1]], dim=1)
    return torch.where(drop, prev, xb)


def train_torch(model, Xtr, ytr, Xes, yes, cap=CAP, epochs=CFG["epochs"], lr=CFG["lr"], bs=CFG["batch"],
                patience=CFG["patience"], late_weight: float = 1.0, augment=None):
    """Mini-batch training with early stopping on an inner hold-out; loss = (asymmetrically) weighted MSE."""
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy((ytr / cap).astype(np.float32))
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm, tot = torch.randperm(len(Xt), generator=gen), 0.0
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            xb, yb = Xt[idx].to(DEVICE), yt[idx].to(DEVICE)
            if augment is not None:
                xb = augment(xb)
            err = model(xb) - yb
            w = 1.0 + (late_weight - 1.0) * (err > 0).float()   # late (over-estimated RUL) errors weigh more
            loss = (w * err ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        val = rmse(yes, np.clip(torch_apply(model, Xes) * cap, 0, cap))
        sched.step(val)
        hist.append((ep + 1, np.sqrt(tot / len(Xt)) * cap, val))
        if val < best - 1e-3:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist, columns=["epoch", "train_rmse", "es_rmse"])


class RULModel:
    """Uniform fit/predict wrapper around tabular and sequence models. All preprocessing is fitted on `fit` data only."""

    def __init__(self, name, kind, factory, sensors=None, late_weight=1.0, augment=None):
        self.name, self.kind, self.factory = name, kind, factory
        self.sensors = sensors or SENSORS
        self.late_weight, self.augment = late_weight, augment

    def fit(self, df: pd.DataFrame):
        t0 = time.time()
        if self.kind == "tab":
            F = engineer_features(df, self.sensors)
            self.cols = [c for c in F.columns if c not in ("unit", "RUL", "RUL_true")]
            self.model = self.factory().fit(F[self.cols], F["RUL"])
        else:
            units = np.sort(df["unit"].unique())
            es_units = units[-max(1, int(round(0.15 * len(units)))):]  # most recent engines -> early stopping
            tr, es = df[~df.unit.isin(es_units)], df[df.unit.isin(es_units)]
            self.scaler = StandardScaler().fit(tr[self.sensors])
            Xtr, mtr = build_windows(tr, self.sensors, W, self.scaler)
            Xes, mes = build_windows(es, self.sensors, W, self.scaler)
            set_seed()
            self.model, self.history = train_torch(self.factory(len(self.sensors)), Xtr, mtr["RUL"].to_numpy(),
                                                   Xes, mes["RUL"].to_numpy(), late_weight=self.late_weight,
                                                   augment=self.augment)
        self.fit_seconds = time.time() - t0
        return self

    def windows(self, df, last_only=False):
        return build_windows(df, self.sensors, W, self.scaler, last_only)

    def predict(self, df: pd.DataFrame, last_only: bool = False):
        if self.kind == "tab":
            F = engineer_features(df, self.sensors)
            if last_only:
                F = F.groupby("unit").tail(1)
            pred = self.model.predict(F[self.cols])
            meta = F[["unit", "cycle", "RUL", "RUL_true"]].reset_index(drop=True)
        else:
            X, meta = self.windows(df, last_only)
            pred = torch_apply(self.model, X) * CAP
        return meta, np.clip(pred, 0, CAP)


MODEL_SPECS = {
    "RandomForest": dict(kind="tab", factory=lambda: RandomForestRegressor(
        n_estimators=60 if FAST else 200, max_depth=14, min_samples_leaf=5, max_features=0.3, n_jobs=-1, random_state=SEED)),
    "LightGBM": dict(kind="tab", factory=lambda: lgb.LGBMRegressor(
        n_estimators=150 if FAST else 600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, verbose=-1)),
    "LSTM-Attn": dict(kind="seq", factory=lambda n: LSTMAttention(n)),
    "GRU": dict(kind="seq", factory=lambda n: GRUNet(n)),
    "TCN": dict(kind="seq", factory=lambda n: TCN(n)),
}


def make_model(name, **kw) -> RULModel:
    return RULModel(name, **MODEL_SPECS[name], **kw)


# %% [markdown]
# ## 6. Rolling-origin cross-validation (Part A)
# **Why not k-fold?** Rows of one engine are strongly auto-correlated; shuffled k-fold puts cycle *t* in training and cycle *t+1* of the
# *same engine* in validation, so the model interpolates instead of forecasting. We demonstrate the optimistic bias explicitly.
#
# **Our protocol** (engine-grouped, forward-chaining = rolling origin over the fleet): engines are treated as entering service in unit-ID
# order. Fold *k* trains on engines `1 … n_k` and validates on the *next* block of unseen engines; the origin then rolls forward
# (expanding window). Each validation engine is scored (i) at every cycle and (ii) at 5 random truncation points, which mimics how the
# official test set cuts trajectories before failure. Scalers, early-stopping sets and all fitted state come from the training block only.

# %%
def rolling_origin_folds(units, n_folds: int = 4, min_train_frac: float = 0.4):
    units = np.sort(np.asarray(units))
    n, start = len(units), int(min_train_frac * len(units))
    step = (n - start) // n_folds
    folds = []
    for k in range(n_folds):
        end = n if k == n_folds - 1 else start + (k + 1) * step
        folds.append((units[: start + k * step], units[start + k * step: end]))
    return folds


units_all = np.sort(train.unit.unique())
FOLDS = rolling_origin_folds(units_all, CFG["n_folds"])
_rng = np.random.default_rng(SEED)
CUTS = {u: set(_rng.choice(np.arange(1, life[u] + 1), CFG["cuts_per_engine"], replace=False)) for u in units_all}

# Fold diagram
fig, ax = plt.subplots(figsize=(10, 2.4))
for k, (tr_u, va_u) in enumerate(FOLDS):
    es_n = max(1, int(round(0.15 * len(tr_u))))
    ax.barh(k, len(tr_u) - es_n, left=0, color="#1f77b4", label="train" if k == 0 else None)
    ax.barh(k, es_n, left=len(tr_u) - es_n, color="#9ecae1", label="early-stop (seq. models)" if k == 0 else None)
    ax.barh(k, len(va_u), left=len(tr_u), color="#ff7f0e", label="validation" if k == 0 else None)
    ax.text(len(tr_u) + len(va_u) + 1, k, f"train 1-{tr_u.max()}  →  val {va_u.min()}-{va_u.max()}", va="center", fontsize=8)
ax.set_yticks(range(len(FOLDS)), [f"fold {k + 1}" for k in range(len(FOLDS))]); ax.invert_yaxis()
ax.set_xlim(0, 130); ax.set_xlabel("engines in order of entry into service (unit id)"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("Rolling-origin (expanding window, engine-grouped) cross-validation")
savefig("04_rolling_origin_folds")


def cv_metrics(meta: pd.DataFrame, pred: np.ndarray) -> dict:
    m = meta.assign(pred=pred)
    cut = m[[c in CUTS[u] for u, c in zip(m.unit, m.cycle)]]
    e = evaluate(cut["RUL"], cut["pred"])
    return {"RMSE_all": rmse(m["RUL"], m["pred"]), "RMSE_trunc": e["RMSE"], "Score_trunc_mean": e["Score_mean"],
            "late_frac": e["late_frac"]}


# %% [markdown]
# ### 6.1 Leakage demonstration: shuffled k-fold vs rolling-origin (LightGBM)

# %%
def leakage_demo():
    F = F_train
    rows = []
    for k, (tr_idx, va_idx) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(F)):
        mdl = MODEL_SPECS["LightGBM"]["factory"]().fit(F.iloc[tr_idx][TAB_COLS], F.iloc[tr_idx]["RUL"])
        p = np.clip(mdl.predict(F.iloc[va_idx][TAB_COLS]), 0, CAP)
        rows.append({"protocol": "shuffled row-level 5-fold (leaky)", "fold": k + 1,
                     **cv_metrics(F.iloc[va_idx][["unit", "cycle", "RUL"]].reset_index(drop=True), p)})
    for k, (tr_u, va_u) in enumerate(FOLDS):
        trm, vam = F.unit.isin(tr_u), F.unit.isin(va_u)
        mdl = MODEL_SPECS["LightGBM"]["factory"]().fit(F.loc[trm, TAB_COLS], F.loc[trm, "RUL"])
        p = np.clip(mdl.predict(F.loc[vam, TAB_COLS]), 0, CAP)
        rows.append({"protocol": "rolling-origin, engine-grouped", "fold": k + 1,
                     **cv_metrics(F.loc[vam, ["unit", "cycle", "RUL"]].reset_index(drop=True), p)})
    return pd.DataFrame(rows)


leak = leakage_demo()
leak_summary = leak.groupby("protocol")[["RMSE_all", "RMSE_trunc", "Score_trunc_mean"]].mean()
print(leak_summary.round(2))
RESULTS["leakage_demo"] = leak_summary.round(3).to_dict(orient="index")

# %% [markdown]
# ### 6.2 Rolling-origin CV of all five models

# %%
cv_rows, oof = [], []
for name in MODEL_SPECS:
    for k, (tr_u, va_u) in enumerate(FOLDS):
        mdl = make_model(name).fit(train[train.unit.isin(tr_u)])
        meta, pred = mdl.predict(train[train.unit.isin(va_u)])
        cv_rows.append({"model": name, "fold": k + 1, **cv_metrics(meta, pred), "fit_s": mdl.fit_seconds})
        oof.append(meta.assign(pred=pred, model=name, fold=k + 1))
        print(f"{name:12s} fold {k + 1}: {cv_rows[-1]['RMSE_trunc']:.2f} RMSE (trunc) | {mdl.fit_seconds:.0f}s")
cv = pd.DataFrame(cv_rows)
oof = pd.concat(oof, ignore_index=True)
cv_summary = cv.groupby("model")[["RMSE_all", "RMSE_trunc", "Score_trunc_mean", "late_frac", "fit_s"]].agg(["mean", "std"])
cv_summary = cv_summary.reindex(list(MODEL_SPECS))
cv.to_csv(RES_DIR / "cv_folds.csv", index=False)
display(cv_summary.round(2)) if IN_NOTEBOOK else print(cv_summary.round(2))
RESULTS["cv"] = {m: {k: round(float(cv_summary.loc[m, (k, "mean")]), 3) for k in ["RMSE_all", "RMSE_trunc", "Score_trunc_mean", "late_frac"]}
                 | {"RMSE_trunc_std": round(float(cv_summary.loc[m, ("RMSE_trunc", "std")]), 3)} for m in MODEL_SPECS}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
sns.barplot(cv, x="model", y="RMSE_trunc", hue="model", palette=PALETTE, ax=axes[0], errorbar="sd")
sns.barplot(cv, x="model", y="Score_trunc_mean", hue="model", palette=PALETTE, ax=axes[1], errorbar="sd")
axes[0].set_title("Rolling-origin CV: RMSE at random truncation points"); axes[1].set_title("CV: mean asymmetric PHM score")
for ax in axes:
    ax.set_xlabel("")
savefig("05_cv_comparison")

# %% [markdown]
# ## 7. Final training on all 100 engines and evaluation on the official test set
# Each test engine is scored once, at its last observed cycle, against the true RUL from `RUL_FD001.txt` (uncapped — the stricter,
# operationally honest convention). Two LSTM-Attn variants are added as ablations: an **asymmetric loss** (late errors ×3) and
# **noise/drop-out augmentation** (used later in the stress test).

# %%
FINAL = {}
for name in MODEL_SPECS:
    FINAL[name] = make_model(name).fit(train)
FINAL["LSTM-Attn (asym. loss)"] = make_model("LSTM-Attn", late_weight=3.0).fit(train)
FINAL["LSTM-Attn (noise-aug.)"] = make_model("LSTM-Attn", augment=noise_dropout_augment).fit(train)
FINAL["LSTM-Attn (noise-aug.)"].name = "LSTM-Attn (noise-aug.)"

test_rows, PRED_LAST, PRED_ALL = [], {}, {}
for name, mdl in FINAL.items():
    meta_l, p_l = mdl.predict(test, last_only=True)
    meta_a, p_a = mdl.predict(test)
    PRED_LAST[name], PRED_ALL[name] = meta_l.assign(pred=p_l), meta_a.assign(pred=p_a)
    e = evaluate(meta_l["RUL_true"], p_l)
    e_cap = evaluate(meta_l["RUL"], p_l)
    test_rows.append({"model": name, "RMSE": e["RMSE"], "Score": e["Score"], "MAE": e["MAE"], "late_frac": e["late_frac"],
                      "RMSE_vs_capped": e_cap["RMSE"], "Score_vs_capped": e_cap["Score"], "fit_s": mdl.fit_seconds})
test_res = pd.DataFrame(test_rows).set_index("model")
test_res.to_csv(RES_DIR / "test_results.csv")
display(test_res.round(2)) if IN_NOTEBOOK else print(test_res.round(2))
RESULTS["test"] = test_res.round(3).to_dict(orient="index")

seq_names = ["LSTM-Attn", "GRU", "TCN"]
BEST_SEQ = min(seq_names, key=lambda m: RESULTS["cv"][m]["RMSE_trunc"])
BEST_TAB = min(["RandomForest", "LightGBM"], key=lambda m: RESULTS["cv"][m]["RMSE_trunc"])
print(f"best sequence model by CV: {BEST_SEQ} | best tabular model by CV: {BEST_TAB}")
RESULTS["best"] = {"seq": BEST_SEQ, "tab": BEST_TAB}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, name in zip(axes[:2], [BEST_TAB, BEST_SEQ]):
    d_ = PRED_LAST[name].sort_values("RUL_true")
    ax.plot(range(len(d_)), d_["RUL_true"], "k-", lw=1.5, label="true RUL")
    ax.scatter(range(len(d_)), d_["pred"], s=14, color=PALETTE[name], label="predicted")
    ax.vlines(range(len(d_)), d_["RUL_true"], d_["pred"], color=np.where(d_["pred"] > d_["RUL_true"], "#d62728", "#2ca02c"), lw=0.7)
    ax.set_title(f"{name}: test RMSE {test_res.loc[name, 'RMSE']:.1f}, score {test_res.loc[name, 'Score']:.0f}")
    ax.set_xlabel("test engines sorted by true RUL"); ax.set_ylabel("RUL (cycles)"); ax.legend(fontsize=8)
    ax.text(0.02, 0.85, "red = late (unsafe)\ngreen = early", transform=ax.transAxes, fontsize=8)
for name in ["RandomForest", "LightGBM", "LSTM-Attn", "GRU", "TCN"]:
    err = PRED_LAST[name]["pred"] - PRED_LAST[name]["RUL_true"]
    sns.kdeplot(err, ax=axes[2], label=name, color=PALETTE[name], lw=1.6)
axes[2].axvline(0, color="k", lw=0.8); axes[2].set_xlabel("error = predicted − true (cycles)")
axes[2].set_title("Test error distributions (right of 0 = late)"); axes[2].legend(fontsize=8)
savefig("06_test_predictions")

# Learning curves of the final sequence models
plt.figure(figsize=(7, 3))
for name in seq_names:
    h = FINAL[name].history
    plt.plot(h["epoch"], h["es_rmse"], label=f"{name} (early-stop set)", color=PALETTE[name])
plt.xlabel("epoch"); plt.ylabel("RMSE (cycles)"); plt.ylim(10, 50); plt.legend(fontsize=8); plt.title("Sequence-model learning curves")
savefig("07_learning_curves")

# %% [markdown]
# ## 8. Supervised vs unsupervised early-warning (Part B)
# Binary target: **RUL ≤ 30 cycles** at a given cycle, evaluated on every cycle of the 100 test engines.
# * Supervised: LightGBM classifier on rolling features; LSTM-Attn regressor thresholded at predicted RUL ≤ 30.
# * Unsupervised (no failure labels — only "early-life = healthy" is assumed): a dense **autoencoder** trained on healthy windows
#   (true RUL > 125) of training engines, and an **Isolation Forest** on healthy rolling features. Alarm thresholds are the 99th
#   percentile of the anomaly score on healthy windows from held-out training engines.
# A sustained alarm = 3 consecutive alarming cycles. Lead time = true RUL at the first sustained alarm, for the test engines whose
# observed trajectory actually reaches the critical zone.

# %%
class DenseAE(nn.Module):
    def __init__(self, w: int, f: int, z: int = 8):
        super().__init__()
        self.w, self.f = w, f
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(w * f, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, z))
        self.dec = nn.Sequential(nn.Linear(z, 32), nn.ReLU(), nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, w * f))

    def forward(self, x):
        return self.dec(self.enc(x)).view(-1, self.w, self.f)

    def embed(self, x):
        return self.enc(x)


def recon_error(ae, X: np.ndarray) -> np.ndarray:
    return torch_apply(lambda xb: ((ae(xb) - xb) ** 2).mean(dim=(1, 2)), X)


def fit_autoencoder(df_train: pd.DataFrame, sensors, healthy_rul: int = 125, val_frac: float = 0.2):
    """Train an AE on healthy windows only; return (ae, scaler, alarm threshold, healthy val errors)."""
    units = np.sort(df_train.unit.unique())
    val_u = units[-max(1, int(round(val_frac * len(units)))):]
    scaler = StandardScaler().fit(df_train[sensors])
    X, m = build_windows(df_train, sensors, W, scaler)
    healthy = (m["RUL_true"] > healthy_rul).to_numpy()
    tr_mask, va_mask = healthy & ~m.unit.isin(val_u).to_numpy(), healthy & m.unit.isin(val_u).to_numpy()
    set_seed()
    ae = DenseAE(W, len(sensors)).to(DEVICE)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, Xv = torch.from_numpy(X[tr_mask]), X[va_mask]
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, bad = np.inf, None, 0
    for ep in range(CFG["epochs"]):
        ae.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), CFG["batch"]):
            xb = Xt[perm[i:i + CFG["batch"]]].to(DEVICE)
            loss = ((ae(xb) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        ae.eval()
        v = recon_error(ae, Xv).mean()
        if v < best - 1e-4:
            best, bad, best_state = v, 0, {k: t_.clone() for k, t_ in ae.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    ae.load_state_dict(best_state); ae.eval()
    # Threshold on the *smoothed* healthy score, because alarms are raised on the smoothed score.
    val_err = smooth_by_unit(m[va_mask].reset_index(drop=True), recon_error(ae, Xv))
    return ae, scaler, float(np.quantile(val_err, 0.99)), val_err


def smooth_by_unit(meta: pd.DataFrame, x: np.ndarray, span: int = 5) -> np.ndarray:
    return pd.Series(x).groupby(meta["unit"].to_numpy()).transform(lambda s: s.ewm(span=span, adjust=False).mean()).to_numpy()


def sustained(flag: np.ndarray, meta: pd.DataFrame, k: int = 3) -> np.ndarray:
    """True where the last k consecutive cycles of the same engine all alarm."""
    s = pd.Series(flag.astype(int)).groupby(meta["unit"].to_numpy()).transform(lambda v: v.rolling(k, min_periods=k).sum())
    return (s >= k).to_numpy()


AE, AE_SCALER, AE_THR, _ = fit_autoencoder(train, SENSORS)
X_test_ae, meta_test_ae = build_windows(test, SENSORS, W, AE_SCALER)
ae_score = smooth_by_unit(meta_test_ae, recon_error(AE, X_test_ae))

# Isolation forest on healthy rolling features (held-out healthy engines give the threshold)
hold_u = units_all[-20:]
F_h = F_train[(F_train.RUL_true > 125)]
iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(F_h[~F_h.unit.isin(hold_u)][TAB_COLS])
ISO_THR = float(np.quantile(-iso.score_samples(F_h[F_h.unit.isin(hold_u)][TAB_COLS]), 0.99))
F_test = engineer_features(test, SENSORS)
iso_score = smooth_by_unit(F_test, -iso.score_samples(F_test[TAB_COLS]))

# Supervised classifier
clf = lgb.LGBMClassifier(n_estimators=150 if FAST else 400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=SEED, verbose=-1)
clf.fit(F_train[TAB_COLS], (F_train.RUL_true <= CFG["warn_horizon"]).astype(int))
clf_prob = clf.predict_proba(F_test[TAB_COLS])[:, 1]

lstm_all = PRED_ALL["LSTM-Attn"]
assert (lstm_all[["unit", "cycle"]].to_numpy() == F_test[["unit", "cycle"]].to_numpy()).all()
y_warn = (F_test.RUL_true <= CFG["warn_horizon"]).to_numpy()
healthy_mask = (F_test.RUL_true > 125).to_numpy()
detectors = {
    "LightGBM classifier (sup.)": (clf_prob, clf_prob >= 0.5),
    "LSTM-Attn RUL<=30 (sup.)": (-lstm_all["pred"].to_numpy(), lstm_all["pred"].to_numpy() <= CFG["warn_horizon"]),
    "Autoencoder (unsup.)": (ae_score, ae_score > AE_THR),
    "Isolation Forest (unsup.)": (iso_score, iso_score > ISO_THR),
}
crit_units = F_test.groupby("unit").RUL_true.min()
crit_units = crit_units[crit_units <= CFG["warn_horizon"]].index
warn_rows = []
for name, (score, flag) in detectors.items():
    p, r, f1, _ = precision_recall_fscore_support(y_warn, flag, average="binary", zero_division=0)
    alarm = sustained(flag, F_test)
    first = F_test.assign(alarm=alarm)[lambda d_: d_.alarm & d_.unit.isin(crit_units)].groupby("unit").RUL_true.first()
    warn_rows.append({"detector": name, "ROC_AUC": roc_auc_score(y_warn, score), "precision": p, "recall": r, "F1": f1,
                      "false_alarm_rate_healthy": float(flag[healthy_mask].mean()),
                      "engines_warned": f"{len(first)}/{len(crit_units)}", "median_lead_cycles": float(first.median()) if len(first) else np.nan})
warn_res = pd.DataFrame(warn_rows).set_index("detector")
warn_res.to_csv(RES_DIR / "early_warning.csv")
display(warn_res.round(3)) if IN_NOTEBOOK else print(warn_res.round(3))
RESULTS["early_warning"] = warn_res.round(3).to_dict(orient="index")
RESULTS["ae_threshold"] = AE_THR

# %% [markdown]
# ## 9. Latent-space diagnostics with UMAP / t-SNE (Part B)
# (a) LSTM-Attn latent vectors ([attention context, last hidden state], 128-d) for unseen test windows.
# (b) Autoencoder 8-d bottleneck (trained on healthy data only), with individual engine trajectories traced through time.
# Separation of healthy / degrading / critical states in each 2-D map is quantified with silhouette and with 5-fold k-NN stage accuracy.

# %%
rng = np.random.default_rng(SEED)
lstm = FINAL["LSTM-Attn"]
X_test_seq, meta_test_seq = lstm.windows(test)
sub = np.sort(rng.choice(len(X_test_seq), size=min(len(X_test_seq), 1500 if FAST else 4000), replace=False))
Z_lstm = torch_apply(lstm.model.embed, X_test_seq[sub])
Z_ae_all = torch_apply(AE.embed, X_test_ae)
stage_sub = health_stage(meta_test_seq["RUL_true"].to_numpy()[sub])

t = time.time()
emb_lstm_umap = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=SEED).fit_transform(Z_lstm)
emb_lstm_tsne = TSNE(n_components=2, perplexity=40, init="pca", random_state=SEED).fit_transform(Z_lstm)
ae_reducer = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=SEED).fit(Z_ae_all[sub])
emb_ae_umap = ae_reducer.embedding_
print(f"dimensionality reduction: {time.time() - t:.0f}s")

_maps = {"LSTM latent / UMAP": emb_lstm_umap, "LSTM latent / t-SNE": emb_lstm_tsne, "AE bottleneck / UMAP": emb_ae_umap}
sil = {k: float(silhouette_score(v, stage_sub)) for k, v in _maps.items()}
# Health stages lie on a continuum, so silhouette (which rewards compact, separated blobs) understates the structure;
# 5-fold k-NN accuracy of the stage label in the 2-D map measures local separability, and Spearman rho of the RUL vs
# the first map axis measures whether degradation forms an ordered trajectory.
knn_acc = {k: float(cross_val_score(KNeighborsClassifier(15), v, stage_sub, cv=5).mean()) for k, v in _maps.items()}
print("silhouette of health stages:", {k: round(v, 3) for k, v in sil.items()})
print("k-NN (k=15) stage accuracy in 2-D maps:", {k: round(v, 3) for k, v in knn_acc.items()},
      "| majority-class baseline:", round(pd.Series(stage_sub).value_counts(normalize=True).max(), 3))
RESULTS["latent_silhouette"] = sil
RESULTS["latent_knn_acc"] = knn_acc
RESULTS["latent_majority_baseline"] = float(pd.Series(stage_sub).value_counts(normalize=True).max())

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
rul_sub = meta_test_seq["RUL"].to_numpy()[sub]
for ax, emb, title in [(axes[0], emb_lstm_umap, "LSTM-Attn latent · UMAP"), (axes[1], emb_lstm_tsne, "LSTM-Attn latent · t-SNE")]:
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=rul_sub, cmap="RdYlGn", s=5, vmin=0, vmax=CAP)
    ax.set_title(f"{title} (k-NN stage acc. {knn_acc[title.replace(' · ', ' / ').replace('LSTM-Attn', 'LSTM')]:.2f})")
    ax.set_xticks([]); ax.set_yticks([])
plt.colorbar(sc, ax=axes[:2], label="RUL (capped)", fraction=0.025)
for st_name, col in STAGE_COLORS.items():
    msk = stage_sub == st_name
    axes[2].scatter(emb_ae_umap[msk, 0], emb_ae_umap[msk, 1], s=5, color=col, alpha=0.5, label=st_name)
traj_units = PRED_LAST["LSTM-Attn"].sort_values("RUL_true").unit.head(3).tolist()
for u in traj_units:
    idx = np.where(meta_test_ae.unit.to_numpy() == u)[0]
    e = ae_reducer.transform(Z_ae_all[idx])
    e = pd.DataFrame(e).rolling(5, min_periods=1).mean().to_numpy()
    axes[2].plot(e[:, 0], e[:, 1], color="k", lw=1)
    axes[2].scatter(*e[-1], marker="X", s=80, color="k", zorder=5)
    axes[2].annotate(f"engine {u}", e[-1], fontsize=8, xytext=(4, 4), textcoords="offset points")
axes[2].set_title(f"Autoencoder bottleneck · UMAP (k-NN stage acc. {knn_acc['AE bottleneck / UMAP']:.2f})\nblack = engine trajectories, X = last cycle")
axes[2].legend(markerscale=3, fontsize=8); axes[2].set_xticks([]); axes[2].set_yticks([])
plt.savefig(FIG_DIR / "08_latent_space.png", dpi=130, bbox_inches="tight")
plt.show() if IN_NOTEBOOK else plt.close()

# %% [markdown]
# ### 9.1 Do distinct failure modes form distinct clusters? Unsupervised fault-mode discovery on FD003
# FD003 contains two undocumented-per-engine fault modes (HPC and fan degradation). We train the same autoencoder on FD003 healthy
# windows, embed each engine's last 20 cycles, average them per engine, and cluster the 100 engines with k-means. FD001 (one fault mode)
# is the control: a genuine two-mode structure should give a clearly higher silhouette on FD003 than on FD001. Cluster signatures are the
# mean z-score shift of each sensor between healthy life and end of life.

# %%
def end_of_life_profile(df_tr: pd.DataFrame, sensors, last_n: int = 20):
    ae, scaler, _, _ = fit_autoencoder(df_tr, sensors)
    X, m = build_windows(df_tr, sensors, W, scaler)
    eol = (m["RUL_true"] < last_n).to_numpy()
    Z = torch_apply(ae.embed, X[eol])
    Zu = pd.DataFrame(Z).groupby(m.loc[eol, "unit"].to_numpy()).mean()
    zs = pd.DataFrame(scaler.transform(df_tr[sensors]), columns=sensors).assign(unit=df_tr.unit.values, RUL_true=df_tr.RUL_true.values)
    shift = zs[zs.RUL_true < last_n].groupby("unit")[sensors].mean() - zs[zs.RUL_true > 125].groupby("unit")[sensors].mean()
    return Z, m.loc[eol, "unit"].to_numpy(), Zu, shift


fd3_train, _ = load_subset("FD003", CAP)
chan3 = channel_report(fd3_train, COLS[2:])
SENSORS3 = [c for c in chan3.index[~chan3["drop"]] if c.startswith("s")]
print("FD003 kept sensors:", SENSORS3)

profiles = {"FD001": end_of_life_profile(train, SENSORS), "FD003": end_of_life_profile(fd3_train, SENSORS3)}
km_rows, km_labels = [], {}
for fd, (_, _, Zu, _) in profiles.items():
    Zs = StandardScaler().fit_transform(Zu)
    for k in range(2, 6):
        lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(Zs)
        km_rows.append({"subset": fd, "k": k, "silhouette": silhouette_score(Zs, lab)})
        if k == 2:
            km_labels[fd] = lab
km = pd.DataFrame(km_rows).pivot(index="k", columns="subset", values="silhouette")
km.index = km.index.astype(str)
print(km.round(3))
RESULTS["fault_mode_clustering"] = {"silhouette_by_k": km.round(3).to_dict(), "fd003_cluster_sizes":
                                    np.bincount(km_labels["FD003"]).tolist()}

Z3, u3, Zu3, shift3 = profiles["FD003"]
lab_map = dict(zip(Zu3.index, km_labels["FD003"]))
emb3 = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=SEED).fit_transform(Z3)
sig = shift3.groupby(km_labels["FD003"]).mean()
sig.index = [f"cluster {i} (n={(km_labels['FD003'] == i).sum()})" for i in sig.index]
sig.columns = [slabel(s) for s in sig.columns]
RESULTS["fd003_cluster_signature"] = sig.round(2).to_dict(orient="index")

fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1, 0.8, 1.6]})
cl = np.array([lab_map[u] for u in u3])
for c, col in zip([0, 1], ["#1f77b4", "#d62728"]):
    axes[0].scatter(emb3[cl == c, 0], emb3[cl == c, 1], s=4, color=col, alpha=0.6, label=f"cluster {c}")
axes[0].set_title("FD003 end-of-life AE embeddings · UMAP\n(coloured by engine-level k-means cluster)")
axes[0].legend(markerscale=3); axes[0].set_xticks([]); axes[0].set_yticks([])
km.plot(marker="o", ax=axes[1]); axes[1].set_ylabel("silhouette"); axes[1].set_title("Engine clustering quality vs k")
sns.heatmap(sig, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=axes[2], cbar_kws={"label": "z-shift healthy→failure"})
axes[2].set_title("Degradation signature of each FD003 cluster"); axes[2].tick_params(axis="x", rotation=60)
savefig("09_fault_mode_clusters")

# %% [markdown]
# ## 10. Sensor-corruption stress test (Part B)
# Corruptions are injected into the **raw test telemetry** before any preprocessing, so the full pipeline is exercised:
# * **Gaussian noise** with σ = level × (training std of each sensor).
# * **Missing packets**: each sensor reading dropped independently with probability p, then imputed causally by forward-fill (last
#   received packet) with the training mean as fallback; a naive mean-imputation variant is shown for contrast.
# * **Dead sensor**: one channel stuck at its training mean for the whole test trajectory (repeated for every sensor).
# Each setting is averaged over several random seeds.

# %%
TRAIN_MEAN, TRAIN_STD = train[SENSORS].mean(), train[SENSORS].std()


def corrupt(df, noise=0.0, missing=0.0, seed=0, impute="ffill"):
    out = df.copy()
    r = np.random.default_rng(seed)
    vals = out[SENSORS].to_numpy(float)
    if noise > 0:
        vals = vals + r.normal(size=vals.shape) * (noise * TRAIN_STD.to_numpy())
    if missing > 0:
        vals[r.random(vals.shape) < missing] = np.nan
    out[SENSORS] = vals
    if impute == "ffill":
        out[SENSORS] = out.groupby("unit")[SENSORS].ffill()
    out[SENSORS] = out[SENSORS].fillna(TRAIN_MEAN)
    return out


STRESS_MODELS = [BEST_TAB, "LSTM-Attn", "LSTM-Attn (noise-aug.)"] + ([BEST_SEQ] if BEST_SEQ != "LSTM-Attn" else [])
NOISE_LEVELS = [0, 0.1, 0.25, 0.5, 0.75, 1.0]
MISS_LEVELS = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
stress_rows = []
for name in STRESS_MODELS:
    for kind, levels in [("noise", NOISE_LEVELS), ("missing (ffill)", MISS_LEVELS), ("missing (mean)", MISS_LEVELS)]:
        for lvl in levels:
            for sd in range(CFG["noise_seeds"]):
                kw = {"noise": lvl} if kind == "noise" else {"missing": lvl, "impute": "ffill" if "ffill" in kind else "mean"}
                meta, p = FINAL[name].predict(corrupt(test, seed=sd, **kw), last_only=True)
                e = evaluate(meta["RUL_true"], p)
                stress_rows.append({"model": name, "corruption": kind, "level": lvl, "seed": sd, "RMSE": e["RMSE"], "Score": e["Score"]})
stress = pd.DataFrame(stress_rows)
stress.to_csv(RES_DIR / "stress_test.csv", index=False)
stress_summary = stress.groupby(["corruption", "model", "level"])[["RMSE", "Score"]].mean().round(2)
RESULTS["stress"] = {f"{c}|{m}|{l}": v for (c, m, l), v in stress_summary["RMSE"].items()}

dead_rows = []
for name in [BEST_TAB, "LSTM-Attn", "LSTM-Attn (noise-aug.)"]:
    base = test_res.loc[name, "RMSE"]
    for s in SENSORS:
        df_ = test.copy()
        df_[s] = TRAIN_MEAN[s]
        meta, p = FINAL[name].predict(df_, last_only=True)
        dead_rows.append({"model": name, "sensor": slabel(s), "dRMSE": rmse(meta["RUL_true"], p) - base})
dead = pd.DataFrame(dead_rows)
RESULTS["dead_sensor"] = dead.pivot(index="sensor", columns="model", values="dRMSE").round(2).to_dict()

fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
mcol = {BEST_TAB: PALETTE[BEST_TAB], "LSTM-Attn": PALETTE["LSTM-Attn"], "LSTM-Attn (noise-aug.)": "#17becf", BEST_SEQ: PALETTE[BEST_SEQ]}
for ax, kinds, xl in [(axes[0], ["noise"], "Gaussian noise σ (× sensor std)"),
                      (axes[1], ["missing (ffill)", "missing (mean)"], "packet-loss probability")]:
    for kind in kinds:
        for name in STRESS_MODELS:
            s_ = stress[(stress.corruption == kind) & (stress.model == name)].groupby("level")["RMSE"].agg(["mean", "std"]).fillna(0)
            ax.errorbar(s_.index, s_["mean"], yerr=s_["std"], marker="o", ms=4, capsize=2, color=mcol[name],
                        ls="-" if "mean" not in kind else ":", label=f"{name}" + (" · mean-impute" if "mean" in kind else ""))
    ax.set_xlabel(xl); ax.set_ylabel("test RMSE (cycles)"); ax.legend(fontsize=7)
axes[0].set_title("Graceful degradation under sensor noise"); axes[1].set_title("Graceful degradation under missing packets")
dp = dead.pivot(index="sensor", columns="model", values="dRMSE")
dp = dp.loc[dp.max(axis=1).sort_values(ascending=False).index]
dp.plot.barh(ax=axes[2], color=[mcol[c] for c in dp.columns]); axes[2].invert_yaxis()
axes[2].set_xlabel("RMSE increase when sensor is stuck (cycles)"); axes[2].set_title("Single dead-sensor sensitivity"); axes[2].legend(fontsize=7)
savefig("10_stress_test")
print(stress_summary.unstack("level")["RMSE"])

# %% [markdown]
# ## 11. Feature attribution: Integrated Gradients + attention (Part C)
# Integrated Gradients (IG) attributes the LSTM-Attn prediction to every (cycle, sensor) input:
# `IG_i = (x_i − x'_i) · ∫₀¹ ∂f(x' + α(x − x'))/∂x_i dα` (64-step midpoint Riemann sum).
# The **baseline x′ is a healthy reference window** (mean of all training windows with true RUL > 125), so attributions answer
# *"which sensors moved this engine's predicted RUL away from a healthy engine's?"* and sum to `f(x) − f(x′)` (completeness, checked
# below). Sensor contribution score = −Σₜ IG × 125, i.e. cycles of RUL removed by that sensor; positive = pushes toward failure.
# Critical alerts = test engines whose predicted RUL at the last cycle is ≤ 30.

# %%
def integrated_gradients(model, X: np.ndarray, baseline: np.ndarray, steps: int = 64, bs: int = 512) -> np.ndarray:
    model.eval()
    out = []
    b = torch.from_numpy(baseline.astype(np.float32)).to(DEVICE)
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(DEVICE)
        total = torch.zeros_like(x)
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (b + a * (x - b)).requires_grad_(True)
            total += torch.autograd.grad(model(xi).sum(), xi)[0]
        out.append(((x - b) * total / steps).detach().cpu().numpy())
    return np.concatenate(out)


X_tr_l, m_tr_l = lstm.windows(train)
BASELINE = X_tr_l[(m_tr_l.RUL_true > 125).to_numpy()].mean(axis=0)
X_last, meta_last = lstm.windows(test, last_only=True)
pred_last = torch_apply(lstm.model, X_last) * CAP
IG_last = integrated_gradients(lstm.model, X_last, BASELINE)
f_base = float(torch_apply(lstm.model, BASELINE[None].astype(np.float32))[0] * CAP)
completeness = np.abs(IG_last.sum(axis=(1, 2)) * CAP - (pred_last - f_base))
print(f"f(healthy baseline) = {f_base:.1f} cycles | IG completeness error: median {np.median(completeness):.2f}, max {completeness.max():.2f} cycles")
RESULTS["ig"] = {"baseline_pred": f_base, "completeness_median_err": float(np.median(completeness)), "completeness_max_err": float(completeness.max())}

CONTRIB = pd.DataFrame(-IG_last.sum(axis=1) * CAP, columns=SENSORS)          # (engines, sensors), cycles of RUL removed
CONTRIB.index = meta_last.unit.to_numpy()
DEVIATION = pd.DataFrame((X_last[:, -5:, :] - BASELINE[-5:]).mean(axis=1), columns=SENSORS, index=CONTRIB.index)
alert_units = meta_last.unit[np.clip(pred_last, 0, CAP) <= CFG["warn_horizon"]].to_numpy()
share = CONTRIB.clip(lower=0).div(CONTRIB.clip(lower=0).sum(axis=1), axis=0).fillna(0)
fleet_share = share.loc[alert_units].mean().sort_values(ascending=False)
print(f"{len(alert_units)} critical alerts; fleet-level IG share:")
print((fleet_share * 100).round(1).rename(index=slabel).to_string())
RESULTS["ig_fleet_share_pct"] = {slabel(k): round(float(v) * 100, 1) for k, v in fleet_share.items()}
RESULTS["n_alerts"] = int(len(alert_units))

# Cross-check: LightGBM TreeSHAP aggregated per sensor on the same alert engines
lgbm = FINAL["LightGBM"]
F_last = engineer_features(test, SENSORS).groupby("unit").tail(1).set_index("unit")
shap_vals = lgbm.model.booster_.predict(F_last[lgbm.cols], pred_contrib=True)[:, :-1]
shap_df = pd.DataFrame(shap_vals, columns=lgbm.cols, index=F_last.index)
shap_sensor = pd.DataFrame({s: shap_df[[c for c in lgbm.cols if c == s or c.startswith(s + "_")]].sum(axis=1) for s in SENSORS})
shap_share = (-shap_sensor.loc[alert_units]).clip(lower=0)
shap_share = shap_share.div(shap_share.sum(axis=1), axis=0).mean()
rho = spearmanr(fleet_share[SENSORS], shap_share[SENSORS]).statistic
print(f"Spearman rank agreement IG (LSTM) vs TreeSHAP (LightGBM) sensor importance: {rho:.2f}")
RESULTS["ig_vs_shap_spearman"] = float(rho)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
comp = pd.DataFrame({"Integrated Gradients (LSTM-Attn)": fleet_share, "TreeSHAP (LightGBM)": shap_share}).loc[fleet_share.index] * 100
comp.index = [slabel(s) for s in comp.index]
comp.plot.barh(ax=axes[0], color=["#1f77b4", "#b07aa1"]); axes[0].invert_yaxis()
axes[0].set_xlabel("% of RUL reduction attributed (mean over critical alerts)")
axes[0].set_title(f"Which sensors drive critical alerts? (n={len(alert_units)}, Spearman ρ={rho:.2f})")
att_last = torch_apply(lstm.model.attention, X_last)
is_alert = np.isin(meta_last.unit.to_numpy(), alert_units)
lags = np.arange(-W + 1, 1)
axes[1].plot(lags, att_last[is_alert].mean(0), color="#d62728", label="critical-alert engines")
axes[1].plot(lags, att_last[pred_last > 100].mean(0), color="#2ca02c", label="healthy-looking engines (pred > 100)")
axes[1].axhline(1 / W, color="gray", ls=":", label="uniform")
axes[1].set_xlabel("cycle relative to prediction time"); axes[1].set_ylabel("mean attention weight")
axes[1].set_title("LSTM temporal attention"); axes[1].legend(fontsize=8)
savefig("11_attribution")

# %% [markdown]
# ## 12. Failure trajectory profiling of a single test engine (Part C)
# The profiled engine is the longest test trajectory that ends inside the critical zone (true RUL ≤ 30). For every cycle we plot true
# RUL, LSTM-Attn and LightGBM predictions, and the autoencoder anomaly score. Two events are marked:
# * **Early degradation detected** – first cycle of a 5-cycle sustained LSTM prediction below 100 (the model has left the healthy plateau).
# * **Maintenance alert** – first cycle of a 3-cycle sustained LSTM prediction ≤ 30.
# * **AE anomaly alarm** – first cycle of a 5-cycle sustained autoencoder alarm (unsupervised cross-check).
# The bottom panel shows how per-sensor IG contributions build up over the engine's life.

# %%
cand = PRED_LAST["LSTM-Attn"][PRED_LAST["LSTM-Attn"].RUL_true <= CFG["warn_horizon"]]
PROFILE_UNIT = int(cand.sort_values("cycle", ascending=False).unit.iloc[0])
eng = test[test.unit == PROFILE_UNIT]
pl = PRED_ALL["LSTM-Attn"].query("unit == @PROFILE_UNIT")
pg = PRED_ALL["LightGBM"].query("unit == @PROFILE_UNIT")
ae_u = ae_score[meta_test_ae.unit.to_numpy() == PROFILE_UNIT]
cyc = pl["cycle"].to_numpy()
ONSET_RUL = 100  # predicted RUL 25 cycles below the healthy plateau = model has left the "healthy" regime
onset_alarm = sustained(pl["pred"].to_numpy() < ONSET_RUL, pl, k=5)
ae_alarm = sustained(ae_u > AE_THR, pl, k=5)
rul_alarm = sustained(pl["pred"].to_numpy() <= CFG["warn_horizon"], pl, k=3)
onset_cycle = int(cyc[onset_alarm.argmax()]) if onset_alarm.any() else None
detect_cycle = int(cyc[ae_alarm.argmax()]) if ae_alarm.any() else None
alert_cycle = int(cyc[rul_alarm.argmax()]) if rul_alarm.any() else None
X_eng, _ = lstm.windows(eng)
IG_eng = integrated_gradients(lstm.model, X_eng, BASELINE)
contrib_t = pd.DataFrame(-IG_eng.sum(axis=1) * CAP, columns=SENSORS, index=cyc).clip(lower=0)
top_s = contrib_t.iloc[-1].sort_values(ascending=False).index[:6].tolist()
true_fail = int(eng.cycle.max() + eng.RUL_true.min())
RESULTS["profile"] = {"unit": PROFILE_UNIT, "observed_cycles": int(cyc.max()), "true_rul_last": int(eng.RUL_true.min()),
                      "pred_rul_last": float(pl.pred.iloc[-1]), "failure_cycle": true_fail,
                      "onset_cycle": onset_cycle, "onset_true_rul": None if onset_cycle is None else int(true_fail - onset_cycle),
                      "detect_cycle": detect_cycle,
                      "detect_true_rul": None if detect_cycle is None else int(true_fail - detect_cycle),
                      "alert_cycle": alert_cycle, "alert_true_rul": None if alert_cycle is None else int(true_fail - alert_cycle),
                      "top_sensors": [slabel(s) for s in top_s[:3]]}
print(RESULTS["profile"])

fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
ax1.plot(cyc, eng.RUL_true, "k--", lw=1, label="true RUL")
ax1.plot(cyc, eng.RUL, "k-", lw=1.8, label="true RUL (capped target)")
ax1.plot(cyc, pl.pred, color=PALETTE["LSTM-Attn"], lw=1.8, label="LSTM-Attn prediction")
ax1.plot(cyc, pg.pred, color=PALETTE["LightGBM"], lw=1, alpha=0.8, label="LightGBM prediction")
ax1.axhspan(0, CFG["warn_horizon"], color="#d62728", alpha=0.08)
ax1.set_ylim(0, max(150, eng.RUL_true.max() * 0.9)); ax1.set_ylabel("RUL (cycles)")
ax2 = ax1.twinx()
ax2.plot(cyc, ae_u, color="#9467bd", lw=1, alpha=0.7, label="AE anomaly score")
ax2.axhline(AE_THR, color="#9467bd", ls=":", lw=1); ax2.set_ylabel("AE reconstruction error", color="#9467bd")
events = [(onset_cycle, "early degradation detected\n(pred. RUL < 100, 5 cycles)", "#2ca02c", 0.93),
          (alert_cycle, "maintenance alert\n(pred. RUL ≤ 30)", "#d62728", 0.72),
          (detect_cycle, "AE anomaly alarm", "#9467bd", 0.52)]
for c_, lab_, col, yfrac in events:
    if c_ is not None:
        ax1.axvline(c_, color=col, lw=2)
        ax1.text(c_ - 2, ax1.get_ylim()[1] * yfrac, f"{lab_}\ncycle {c_}, true RUL {true_fail - c_}", color=col, fontsize=8.5,
                 ha="right", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)
ax1.set_title(f"Test engine {PROFILE_UNIT}: true vs predicted RUL (fails at cycle {true_fail}; data ends at cycle {cyc.max()})")
ax3.stackplot(cyc, contrib_t[top_s].T.values, labels=[slabel(s) for s in top_s], alpha=0.85)
ax3.set_ylabel("RUL removed by sensor (cycles, IG)"); ax3.set_xlabel("cycle"); ax3.legend(loc="upper left", fontsize=8, ncol=2)
for c_, col in [(onset_cycle, "#2ca02c"), (detect_cycle, "#9467bd"), (alert_cycle, "#d62728")]:
    if c_ is not None:
        ax3.axvline(c_, color=col, lw=1.5)
savefig("12_engine_trajectory")

# IG heat-map of the final window of the profiled engine
plt.figure(figsize=(10, 3.6))
ig_map = pd.DataFrame(-IG_eng[-1] * CAP, columns=[slabel(s) for s in SENSORS], index=lags).T
sns.heatmap(ig_map, cmap="RdBu_r", center=0, cbar_kws={"label": "cycles of RUL removed"})
plt.xlabel("cycle relative to prediction"); plt.title(f"Engine {PROFILE_UNIT}: Integrated-Gradients map of the alerting window")
savefig("13_ig_heatmap")

# %% [markdown]
# ## 13. Actionable maintenance playbook (Part C)
# The playbook turns model outputs into work orders:
# 1. **Conservative RUL** = predicted RUL − safety margin. The margin is the 90th percentile of *late* error of LSTM-Attn in rolling-origin
#    CV for engines near end of life (true RUL ≤ 60), so ~90 % of engines fail no earlier than the conservative estimate.
# 2. **Priority** on the conservative RUL: P1 ≤ 10 cycles (ground / inspect before next dispatch), P2 ≤ 30 (inspect within the next 10
#    cycles), P3 ≤ 60 (watch-list, pre-order parts), otherwise routine.
# 3. **Component to inspect**: IG sensor shares are summed per engine module; the top module gets the inspection task.

# %%
COMPONENT_ACTIONS = {
    "HPC / core": "Borescope HPC stages (blade-tip erosion, fouling, seal wear); compressor wash; check VSV schedule and bleed valves.",
    "Combustor / fuel": "Inspect fuel nozzles and combustor liner; verify fuel-metering unit and Ps30 transducer.",
    "Fan": "Inspect fan blades for FOD/erosion and imbalance; verify fan-speed pick-ups and bypass duct.",
    "LPC": "Borescope LPC/booster for erosion; check T24 thermocouple calibration.",
    "HPT": "Borescope HPT blades/NGVs for thermal distress; check HPT cooling-air (W31) bleed valve.",
    "LPT": "Check EGT margin trend; borescope LPT blades; verify T50 harness and W32 cooling-air flow.",
    "Bleed system": "Inspect bleed valves and ducting for leaks; verify bleed-enthalpy sensor.",
}
lstm_oof = oof[(oof.model == "LSTM-Attn") & (oof.RUL_true <= 60)]
SAFETY_MARGIN = float(np.quantile((lstm_oof.pred - lstm_oof.RUL_true).clip(lower=0), 0.9))
print(f"safety margin = {SAFETY_MARGIN:.1f} cycles")


def priority(r: float) -> str:
    return "P1 - ground & inspect now" if r <= 10 else "P2 - inspect within 10 cycles" if r <= 30 else \
        "P3 - watch-list / pre-order parts" if r <= 60 else "Routine"


rows = []
for i, u in enumerate(meta_last.unit):
    cons = max(0.0, float(pred_last[i]) - SAFETY_MARGIN)
    pr = priority(cons)
    if pr == "Routine":
        continue
    sh = share.loc[u].sort_values(ascending=False)
    comp_share = sh.groupby(np.array([SENSOR_INFO[s][2] for s in sh.index])).sum().sort_values(ascending=False)
    top3 = ", ".join(f"{SENSOR_INFO[s][0]} {'↑' if DEVIATION.loc[u, s] > 0 else '↓'} {sh[s] * 100:.0f}%" for s in sh.index[:3])
    rows.append({"engine": int(u), "pred_RUL": round(float(pred_last[i]), 1), "conservative_RUL": round(cons, 1),
                 "true_RUL": int(meta_last.RUL_true.iloc[i]), "priority": pr, "top_sensors (IG share)": top3,
                 "inspect": comp_share.index[0], "component_share_%": round(comp_share.iloc[0] * 100),
                 "action": COMPONENT_ACTIONS.get(comp_share.index[0], "General inspection")})
playbook = pd.DataFrame(rows).sort_values("conservative_RUL").reset_index(drop=True)
playbook.to_csv(RES_DIR / "maintenance_playbook.csv", index=False)
with open(RES_DIR / "maintenance_playbook.md", "w", encoding="utf-8") as fh:
    _pb = playbook.drop(columns="action").astype(str)
    fh.write("| " + " | ".join(_pb.columns) + " |\n|" + "---|" * _pb.shape[1] + "\n")
    fh.writelines("| " + " | ".join(r) + " |\n" for r in _pb.to_numpy())
display(playbook.head(20)) if IN_NOTEBOOK else print(playbook.head(20).to_string())

pb_eval = playbook.assign(fails_before_conservative=playbook.true_RUL < playbook.conservative_RUL)
RESULTS["playbook"] = {
    "safety_margin": SAFETY_MARGIN,
    "counts": playbook.priority.value_counts().to_dict(),
    "component_counts": playbook.inspect.value_counts().to_dict(),
    "unsafe_conservative_estimates": int(pb_eval.fails_before_conservative.sum()),
    "p1_p2_true_rul_max": int(playbook[playbook.priority.str[:2].isin(["P1", "P2"])].true_RUL.max()) if len(playbook) else None,
    "rows_top10": playbook.head(10).drop(columns="action").to_dict(orient="records"),
}
# Engines that will truly fail within 30 cycles but were NOT flagged P1/P2 = missed critical engines
truly_crit = set(meta_last.unit[meta_last.RUL_true <= 30])
flagged = set(playbook[playbook.priority.str[:2].isin(["P1", "P2"])].engine)
RESULTS["playbook"]["truly_critical"] = len(truly_crit)
RESULTS["playbook"]["missed_critical"] = sorted(int(x) for x in truly_crit - flagged)
RESULTS["playbook"]["false_p1p2"] = sorted(int(x) for x in flagged - set(meta_last.unit[meta_last.RUL_true <= 45]))
print(json.dumps({k: v for k, v in RESULTS["playbook"].items() if k != "rows_top10"}, indent=1, default=str))

fig, ax = plt.subplots(figsize=(7, 3))
playbook.groupby(["inspect", "priority"]).size().unstack(fill_value=0).plot.barh(stacked=True, ax=ax,
                                                                                    color=["#d62728", "#ff7f0e", "#bcbd22"])
ax.set_xlabel("engines"); ax.set_title("Work orders by component and priority"); ax.legend(fontsize=8)
savefig("14_playbook_summary")

# %% [markdown]
# ## 14. Save metrics

# %%
RESULTS["runtime_min"] = round((time.time() - T0) / 60, 1)
with open(RES_DIR / "metrics.json", "w", encoding="utf-8") as fh:
    json.dump(RESULTS, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(f"done in {RESULTS['runtime_min']} min -> {RES_DIR / 'metrics.json'}")
