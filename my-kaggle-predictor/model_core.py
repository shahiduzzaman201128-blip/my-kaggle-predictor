\
import os, glob, gc, warnings, requests, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch, torch.nn as nn, torch.nn.functional as F
from meteostat import Point, Hourly

warnings.filterwarnings("ignore")
pd.set_option('display.width', 120)
pd.set_option('display.max_columns', 20)

TZ = "Asia/Dhaka"
H  = 24
L  = 1008
SEED = 42; np.random.seed(SEED)
DEVICE = "cuda" if (torch.cuda.is_available()) else "cpu"

CALIB_WINDOW_D = 28
CALIB_CLAMP    = (0.88, 1.22)

DEMAND_URL  = "https://docs.google.com/spreadsheets/d/1wP6cdDoqMjYfi8mNTxScs1l923D7176opluHVvdMAQQ/export?format=csv"
HOLIDAY_URL = "https://docs.google.com/spreadsheets/d/1kH6Y6xh98DEXvp_p2RPE5eqWg9zbXI9_-7tvOBkXilI/export?format=csv"
EVENT_URL   = "https://docs.google.com/spreadsheets/d/1x8G-AyAhZpUVLMdOktS2K2lVmrbrTCAoyf5ebRY32vY/export?format=csv"

def _idempotent_localize(idx: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    if idx.tz is None: return idx.tz_localize(tz)
    return idx.tz_convert(tz)

def to_hourly_tz(df: pd.DataFrame, tz: str = TZ, value_cols=None, interp_limit: int = 6) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[~df.index.isna()]
    df = df.sort_index()
    df.index = _idempotent_localize(df.index, tz)
    if df.index.has_duplicates:
        df = df.groupby(level=0).mean(numeric_only=True)
    df.index = df.index.round("h")
    hourly = df.resample("h").mean(numeric_only=True)
    if value_cols is None:
        value_cols = hourly.select_dtypes(include=[np.number]).columns.tolist()
    if value_cols:
        hourly[value_cols] = hourly[value_cols].interpolate("time", limit=interp_limit).bfill().ffill()
    return hourly

def load_demand(url=DEMAND_URL):
    df = pd.read_csv(url)
    df.columns = [c.strip().lower() for c in df.columns]
    dtc=None
    for c in ['timestamp','time','datetime','date']:
        if c in df.columns: dtc=c; break
    if dtc is None: dtc=df.columns[0]
    valc = [c for c in df.columns if c != dtc][0]
    df = df.rename(columns={dtc:'timestamp', valc:'demand_mw'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp','demand_mw']).set_index('timestamp')
    df['demand_mw'] = pd.to_numeric(df['demand_mw'], errors='coerce')
    df = df.dropna(subset=['demand_mw'])
    df.index = df.index.tz_localize(TZ)
    return to_hourly_tz(df, TZ)

hol = pd.read_csv(HOLIDAY_URL)
hol['Date'] = pd.to_datetime(hol['Date'], errors='coerce', dayfirst=True).dt.normalize()
hol = hol.dropna(subset=['Date']).drop_duplicates(subset=['Date'])
HOL_SET = set(hol['Date'].tolist())

evt = pd.read_csv(EVENT_URL)
evt['start'] = pd.to_datetime(evt['start'], errors='coerce', dayfirst=True)
evt['end']   = pd.to_datetime(evt['end'],   errors='coerce', dayfirst=True)
evt = evt.dropna(subset=['start','end']).copy()
def _tz_fix(s):
    s = pd.to_datetime(s, errors='coerce')
    idx = pd.DatetimeIndex(s)
    if idx.tz is None: return idx.tz_localize(TZ, nonexistent='shift_forward', ambiguous='NaT')
    return idx.tz_convert(TZ)
evt['start'] = _tz_fix(evt['start'])
evt['end']   = _tz_fix(evt['end']) + pd.Timedelta(hours=23, minutes=59)

def EVENTS_ON_DATE(d):
    d0 = pd.Timestamp(d).tz_localize(TZ)
    d1 = d0 + pd.Timedelta(hours=23, minutes=59)
    mask = (evt['start'] <= d1) & (evt['end'] >= d0)
    names = evt.loc[mask, 'Event'].dropna().astype(str).unique().tolist() if 'Event' in evt.columns else []
    return sorted(names)

EVENTS_LIST = sorted([str(x) for x in evt['Event'].dropna().unique().tolist()]) if 'Event' in evt.columns else []

CITIES = {
    'Dhaka': (23.8103, 90.4125), 'Chattogram': (22.3569, 91.7832), 'Khulna': (22.8456, 89.5403),
    'Rajshahi': (24.3745, 88.6042), 'Sylhet': (24.8949, 91.8687), 'Barishal': (22.7010, 90.3535),
    'Rangpur': (25.7439, 89.2752),
}
POP = {"Dhaka": 5979537+4299345, "Chattogram":3230507, "Khulna":719557, "Rajshahi":553288,
       "Sylhet":532839, "Barishal":419484, "Rangpur":708570}
WTS = {k: v/sum(POP.values()) for k,v in POP.items()}

def _blend_span_weather(demand_idx):
    start_utc = demand_idx.min().tz_convert('UTC').tz_localize(None) - pd.Timedelta(days=2)
    end_utc   = demand_idx.max().tz_convert('UTC').tz_localize(None) + pd.Timedelta(days=2)
    frames=[]
    for name,(lat,lon) in CITIES.items():
        p = Point(lat, lon); h = Hourly(p, start_utc, end_utc).fetch()
        if h.empty: continue
        h = (h.tz_localize('UTC') if h.index.tz is None else h.tz_convert('UTC')).tz_convert(TZ).sort_index()
        h = h.rename(columns={'temp':'temp_c','dwpt':'dewpoint_c','prcp':'precip_mm',
                              'wspd':'wind_speed_kmh','pres':'pressure_hpa','rhum':'rel_humidity'})
        if 'wind_speed' not in h.columns:
            if 'wind_speed_kmh' in h.columns: h['wind_speed'] = h['wind_speed_kmh']/3.6
            elif 'wspd' in h.columns:        h['wind_speed'] = h['wspd']/3.6
        keep=[c for c in ['temp_c','dewpoint_c','rel_humidity','wind_speed','precip_mm','pressure_hpa'] if c in h.columns]
        h = h[keep].copy(); h['city']=name
        h = h.reset_index().rename(columns={'time':'timestamp'})
        frames.append(h)
    allh = pd.concat(frames, ignore_index=True).sort_values('timestamp')
    allh['timestamp'] = _idempotent_localize(pd.DatetimeIndex(pd.to_datetime(allh['timestamp'])), TZ)
    allh = allh.set_index('timestamp')
    outs=[]
    for col in ['temp_c','dewpoint_c','rel_humidity','wind_speed','precip_mm','pressure_hpa']:
        if col not in allh.columns: continue
        wide = allh.pivot_table(index=allh.index, columns='city', values=col, aggfunc='mean')
        w = pd.Series({c:WTS.get(c,0.0) for c in wide.columns}, index=wide.columns)
        denom = w[wide.notna().any()].sum()
        s = (wide.multiply(w,axis=1).sum(axis=1)/(denom if denom>0 else np.nan)).rename(col)
        outs.append(s)
    wx = pd.concat(outs, axis=1)
    wx = to_hourly_tz(wx, TZ, value_cols=list(wx.columns), interp_limit=6)
    wx['is_raining'] = (wx.get('precip_mm', pd.Series(0, index=wx.index)).fillna(0) > 0.0).astype('int8')
    wx['hour'] = wx.index.hour; wx['day_of_week'] = wx.index.dayofweek; wx['month'] = wx.index.month
    return wx

def _open_meteo_city_day(date_str, lat, lon, tz=TZ):
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}"
           "&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,"
           "precipitation,pressure_msl,wind_speed_10m"
           f"&timezone={tz}&start_date={date_str}&end_date={date_str}")
    r = requests.get(url, timeout=20); r.raise_for_status()
    js = r.json(); h = js.get("hourly", {})
    times = h.get("time", [])
    if not times: raise RuntimeError("Open-Meteo empty response")
    idx = pd.to_datetime(times).tz_localize(tz)
    df = pd.DataFrame(index=idx)
    if "temperature_2m" in h:        df["temp_c"]        = h["temperature_2m"]
    if "dew_point_2m" in h:          df["dewpoint_c"]    = h["dew_point_2m"]
    if "relative_humidity_2m" in h:  df["rel_humidity"]  = h["relative_humidity_2m"]
    if "wind_speed_10m" in h:        df["wind_speed"]    = h["wind_speed_10m"]
    if "precipitation" in h:         df["precip_mm"]     = h["precipitation"]
    if "pressure_msl" in h:          df["pressure_hpa"]  = h["pressure_msl"]
    return df.astype("float32")

def _day_hours(date_str, tz=TZ):
    D0 = pd.Timestamp(date_str).tz_localize(tz)
    return pd.date_range(D0, D0 + pd.Timedelta(hours=23), freq='h', tz=tz)

def _is_future_date(date_str, tz=TZ):
    d0  = pd.Timestamp(date_str).tz_localize(tz).normalize()
    now = pd.Timestamp.now(tz=tz).normalize()
    return d0 >= now

demand_df = load_demand()
wx = _blend_span_weather(demand_df.index)
inter = demand_df.index.intersection(wx.index)
feat = demand_df.loc[inter].join(wx.loc[inter], how="inner").copy()
feat_dates_naive = feat.index.tz_convert(TZ).tz_localize(None).normalize()
feat['is_holiday'] = feat_dates_naive.isin(HOL_SET).astype(int)

feat['is_event'] = 0
idx = feat.index
for _, r in evt.iterrows():
    m = (idx >= r['start']) & (idx <= r['end'])
    if m.any(): feat.loc[m, 'is_event'] = 1

base_c = 18.0
feat['hdd'] = (base_c - feat['temp_c']).clip(lower=0.0)
feat['cdd'] = (feat['temp_c'] - base_c).clip(lower=0.0)
feat['temp_c2']  = feat['temp_c']**2
feat['twb_like'] = 0.7*feat['dewpoint_c'] + 0.3*feat['temp_c']
feat['hdd7']     = feat['hdd'].rolling(24*7,  min_periods=1).sum()
feat['cdd7']     = feat['cdd'].rolling(24*7,  min_periods=1).sum()
feat['lag_24']   = feat['demand_mw'].shift(24)
feat['lag_168']  = feat['demand_mw'].shift(168)
feat['ma_24']    = feat['demand_mw'].rolling(24,  min_periods=1).mean()
feat['ma_168']   = feat['demand_mw'].rolling(168, min_periods=1).mean()
feat['std_24']   = feat['demand_mw'].rolling(24,  min_periods=1).std().fillna(0.0)
feat['std_168']  = feat['demand_mw'].rolling(168, min_periods=1).std().fillna(0.0)
feat = feat.dropna().copy()

def _make_hour_of_week_onehot(idx):
    how = idx.dayofweek.values*24 + idx.hour.values
    cat = pd.Categorical(how, categories=list(range(168)))
    oh  = pd.get_dummies(cat, prefix="how", drop_first=True)
    full = [f"how_{i}" for i in range(1,168)]
    for c in full:
        if c not in oh.columns: oh[c] = 0
    oh.index = idx
    return oh[full].astype("float32")

def _make_yearly_fourier(idx, K=5):
    t = 2*np.pi*idx.dayofyear.values/365.25
    cols = {}
    for k in range(1,K+1): cols[f"sin{k}"] = np.sin(k*t)
    for k in range(1,K+1): cols[f"cos{k}"] = np.cos(k*t)
    return pd.DataFrame(cols, index=idx).astype("float32")

how_oh_train = _make_hour_of_week_onehot(feat.index)
X_four_train = _make_yearly_fourier(feat.index, K=5)
X_exo_train  = pd.DataFrame(index=feat.index)
X_exo_train['is_holiday']   = feat['is_holiday'].astype('float32')
X_exo_train['is_event']     = feat['is_event'].astype('float32')
X_exo_train['temp_c']       = feat['temp_c'].astype('float32')
X_exo_train['rel_humidity'] = feat['rel_humidity'].astype('float32')
X_design = pd.concat([how_oh_train, X_four_train, X_exo_train[['is_holiday','is_event','temp_c','rel_humidity']]], axis=1).reindex(feat.index).fillna(0.0).astype('float32')
BASELINE_COLS = X_design.columns.tolist()

i_tr_full = int(len(feat)*0.6)
ridge = Ridge(alpha=5.0, fit_intercept=True, random_state=SEED)
ridge.fit(X_design.iloc[:i_tr_full].values, feat.iloc[:i_tr_full]['demand_mw'].values)
feat['baseline'] = ridge.predict(X_design.values).astype(np.float32)
feat['residual'] = (feat['demand_mw'] - feat['baseline']).astype(np.float32)

EXCLUDE = {'demand_mw','baseline','residual','how'}
FEATURE_COLS = [c for c in feat.columns if c not in EXCLUDE]
if 'is_raining' not in FEATURE_COLS and 'is_raining' in feat.columns:
    FEATURE_COLS.append('is_raining')

def mk_supervised(X, y, b, L=1008, H=24):
    Xs, Ys, Bs = [], [], []
    for t in range(L, len(y)-H):
        Xs.append(X[t-L:t, :]); Ys.append(y[t:t+H]); Bs.append(b[t:t+H])
    return np.stack(Xs), np.stack(Ys), np.stack(Bs)

X_all, Y_all, B_all = mk_supervised(
    feat[FEATURE_COLS].astype(np.float32).values,
    feat['residual'].astype(np.float32).values,
    feat['baseline'].astype(np.float32).values, L=L, H=H
)
i_tr = int(len(X_all)*0.6); i_va = int(len(X_all)*0.8)
X_train, X_val = X_all[:i_tr], X_all[i_tr:i_va]
feat_scaler = StandardScaler().fit(X_train.reshape(-1, X_train.shape[-1]))
y_scaler    = StandardScaler().fit(Y_all[:i_tr].reshape(-1,1))

class TCNBlock(nn.Module):
    def __init__(self,in_ch,out_ch,k=3,d=1,groups=1,dropout=0.15):
        super().__init__()
        self.k,self.d = k,d
        self.conv = nn.Conv1d(in_ch,out_ch,kernel_size=k,dilation=d,padding=0,groups=groups,bias=False)
        self.gn   = nn.GroupNorm(num_groups=4 if out_ch>=4 else 1, num_channels=out_ch)
        self.do   = nn.Dropout(dropout)
        self.res  = nn.Conv1d(in_ch,out_ch,1,bias=False) if in_ch!=out_ch else nn.Identity()
    def forward(self,x):
        left = (self.k-1)*self.d
        y = self.conv(F.pad(x,(left,0)))
        y = self.gn(F.gelu(y))
        y = self.do(y)
        return y + self.res(x)

class DeepTCN(nn.Module):
    def __init__(self,in_ch,chs=(128,192,256,256,256),k=3,dropout=0.15):
        super().__init__()
        layers=[]; cin=in_ch; d=1
        for c in chs:
            layers.append(TCNBlock(cin,c,k=k,d=d,groups=1,dropout=dropout))
            cin=c; d*=2
        self.net  = nn.Sequential(*layers)
        self.proj = nn.Conv1d(cin,1,1)
    def forward(self,x):
        z = self.net(x.permute(0,2,1))
        z = self.proj(z).squeeze(1)
        return z.unsqueeze(-1)

class GRU_MHAttn(nn.Module):
    def __init__(self, in_dim=1, hid=224, nheads=4, dropout=0.15):
        super().__init__()
        self.gru = nn.GRU(in_dim, hid, num_layers=2, batch_first=True, dropout=dropout)
        self.mha = nn.MultiheadAttention(hid, num_heads=nheads, batch_first=True, dropout=dropout)
        self.do  = nn.Dropout(dropout)
    def forward(self, x):
        h,_ = self.gru(x)
        q = h[:,-1:,:]
        ctx,_ = self.mha(q, h, h)
        return self.do(ctx.squeeze(1))

class HybridV35(nn.Module):
    def __init__(self, feat_dim, out_h=24, hid=224, dropout=0.15):
        super().__init__()
        self.tcn  = DeepTCN(in_ch=feat_dim, chs=(128,192,256,256,256), k=3, dropout=dropout)
        self.head = GRU_MHAttn(1, hid=hid, nheads=4, dropout=dropout)
        self.W    = nn.Parameter(torch.empty(out_h, hid)); nn.init.xavier_uniform_(self.W)
        self.b    = nn.Parameter(torch.zeros(out_h))
    def forward(self, x, bn):
        z = self.tcn(x)
        ctx = self.head(z)
        resid = ctx @ self.W.t() + self.b
        yhat  = resid + bn
        return resid, yhat, ctx

model = HybridV35(len(FEATURE_COLS), out_h=H, hid=224, dropout=0.15).to(DEVICE)
model.eval()

def _hour_of_week_idx(idx: pd.DatetimeIndex):
    return idx.dayofweek.values*24 + idx.hour.values

def how_ratio_vector_for_date(date_str, window_days=CALIB_WINDOW_D, clamp=CALIB_CLAMP, pct=50):
    day_hours = _day_hours(date_str, TZ)
    hist_end  = day_hours[0] - pd.Timedelta(hours=1)
    hist_start= hist_end - pd.Timedelta(days=window_days)
    hslice = feat.loc[(feat.index >= hist_start) & (feat.index <= hist_end)]
    if len(hslice) < 24*7:
        return np.ones(24, dtype="float32")
    base = np.maximum(hslice['baseline'].astype(float).values, 1e-6)
    ratio = np.clip(hslice['demand_mw'].astype(float).values / base, clamp[0], clamp[1])
    how_hist = _hour_of_week_idx(hslice.index)
    per_by_how = {}
    for h in range(168):
        vals = ratio[how_hist == h]
        if vals.size:
            per_by_how[h] = float(np.percentile(vals, pct))
    overall = float(np.percentile(ratio, pct))
    how_next = _hour_of_week_idx(day_hours)
    vec = np.array([per_by_how.get(h, overall) for h in how_next], dtype="float32")
    vec = np.nan_to_num(vec, nan=overall)
    return np.clip(vec, clamp[0], clamp[1])

def event_flags_for_day(horizon_idx: pd.DatetimeIndex):
    flags = pd.DataFrame(index=horizon_idx, data={"is_event":0,"is_flood":0,"is_heatwave":0})
    if evt is None or evt.empty: return flags.astype("int8")
    ecopy = evt.copy()
    ecopy["start"] = _tz_fix(ecopy["start"])
    ecopy["end"]   = _tz_fix(ecopy["end"])
    names = ecopy["Event"].astype(str).str.lower() if "Event" in ecopy.columns else pd.Series([""]*len(ecopy))
    for (_, r), name in zip(ecopy.iterrows(), names):
        overlap = (horizon_idx >= r["start"]) & (horizon_idx <= r["end"])
        if not overlap.any(): continue
        flags.loc[overlap, "is_event"] = 1
        if "flood" in name: flags.loc[overlap, "is_flood"] = 1
        if "heatwave" in name or "heat wave" in name: flags.loc[overlap, "is_heatwave"] = 1
    return flags.astype("int8")

def _make_hour_of_week_onehot_for_idx(idx):
    how = idx.dayofweek.values*24 + idx.hour.values
    cat = pd.Categorical(how, categories=list(range(168)))
    oh  = pd.get_dummies(cat, prefix="how", drop_first=True)
    full = [f"how_{i}" for i in range(1,168)]
    for c in full:
        if c not in oh.columns: oh[c] = 0
    oh.index = idx
    return oh[full].astype("float32")

def _make_yearly_fourier_for_idx(idx, K=5):
    t = 2*np.pi*idx.dayofyear.values/365.25
    cols = {}
    for k in range(1,K+1): cols[f"sin{k}"] = np.sin(k*t)
    for k in range(1,K+1): cols[f"cos{k}"] = np.cos(k*t)
    return pd.DataFrame(cols, index=idx).astype("float32")

def build_baseline_design_for_day(
    date_str, tz=TZ, K=5, prefer_forecast=True,
    override_is_holiday: bool | None = None,
    override_is_event:   bool | None = None,
):
    horizon_idx = _day_hours(date_str, tz)
    use_forecast = prefer_forecast and _is_future_date(date_str, tz=tz)
    if use_forecast:
        try:
            frames=[]
            for name,(lat,lon) in CITIES.items():
                dfc = _open_meteo_city_day(date_str, lat, lon, tz); dfc["city"]=name; frames.append(dfc)
            allh = pd.concat(frames).sort_index()
            outs=[]
            for col in ['temp_c','dewpoint_c','rel_humidity','wind_speed','precip_mm','pressure_hpa']:
                if col not in allh.columns: continue
                wide = allh.pivot_table(index=allh.index, columns='city', values=col, aggfunc='mean')
                w = pd.Series({c: WTS.get(c,0.0) for c in wide.columns}, index=wide.columns)
                denom = w[wide.notna().any()].sum()
                s = (wide.multiply(w, axis=1).sum(axis=1) / (denom if denom>0 else np.nan)).rename(col)
                outs.append(s)
            day_wx = pd.concat(outs, axis=1).reindex(horizon_idx).interpolate("time").bfill().ffill()
        except Exception:
            day_wx = _blend_span_weather(horizon_idx).reindex(horizon_idx).interpolate("time").bfill().ffill()
    else:
        day_wx = _blend_span_weather(horizon_idx).reindex(horizon_idx).interpolate("time").bfill().ffill()

    X_cal = pd.DataFrame(index=horizon_idx)
    X_cal['is_holiday'] = (horizon_idx.tz_convert(tz).tz_localize(None).normalize().isin(HOL_SET)).astype('int8')
    ev_flags = event_flags_for_day(horizon_idx)
    if override_is_holiday is not None:
        X_cal['is_holiday'] = int(bool(override_is_holiday))
    if override_is_event is not None:
        ev_flags['is_event'] = int(bool(override_is_event))

    how_oh = _make_hour_of_week_onehot_for_idx(horizon_idx)
    X_four = _make_yearly_fourier_for_idx(horizon_idx, K=K)
    X_exo_for_ridge = pd.DataFrame({
        "is_holiday":   X_cal['is_holiday'].astype('float32'),
        "is_event":     ev_flags['is_event'].astype('float32'),
        "temp_c":       day_wx['temp_c'].astype('float32'),
        "rel_humidity": day_wx['rel_humidity'].astype('float32')
    }, index=horizon_idx)
    X_b_full = pd.concat([how_oh, X_four, X_exo_for_ridge], axis=1).astype('float32')

    global BASELINE_COLS
    X_b_for_ridge = pd.DataFrame(index=horizon_idx, columns=BASELINE_COLS, dtype='float32')
    for c in BASELINE_COLS:
        X_b_for_ridge[c] = X_b_full[c] if c in X_b_full.columns else 0.0
    X_b_for_ridge = X_b_for_ridge.fillna(0.0)

    X_extra = pd.concat([X_b_full, ev_flags[['is_flood','is_heatwave']]], axis=1)
    return horizon_idx, day_wx, X_b_for_ridge, X_extra

def _impute_hist_with_scaler_means(hist_df: pd.DataFrame, feature_cols, scaler):
    mu = pd.Series(np.asarray(scaler.mean_, dtype="float32"), index=feature_cols)
    for c in feature_cols:
        if c not in hist_df.columns: hist_df[c] = mu[c]
    return hist_df[feature_cols].fillna(mu)

def _std_window_ending_at(end_hist, L_target, feature_cols, min_steps=128):
    hist_full = feat.loc[:end_hist, feature_cols]
    if len(hist_full) < min_steps:
        raise RuntimeError(f"Not enough history up to {end_hist}: have {len(hist_full)}, need ≥{min_steps}.")
    hist = hist_full.tail(min(L_target, len(hist_full))).copy()
    hist_imp = _impute_hist_with_scaler_means(hist, feature_cols, feat_scaler)
    X_last = hist_imp.values.astype("float32")[None, :, :]
    X_last_std = feat_scaler.transform(X_last.reshape(-1, X_last.shape[-1])).reshape(X_last.shape)
    return np.nan_to_num(X_last_std, 0.0, 0.0, 0.0), len(hist)

_ckpt_loaded = False

def set_checkpoint_from_folder(folder="./outputs/dynamic"):
    global _ckpt_loaded, model
    ckpts = sorted(glob.glob(os.path.join(folder, "hybrid_v35_online_*.pt"))) \
         or sorted(glob.glob(os.path.join(folder, "hybrid_v35_base.pt")))
    if not ckpts:
        raise RuntimeError("No checkpoint found in outputs/dynamic. Place your .pt file there.")
    state = torch.load(ckpts[-1], map_location=torch.device('cpu'))
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    need_in = model.state_dict()["tcn.net.0.conv.weight"].shape[1]
    have_in = state.get("tcn.net.0.conv.weight", torch.empty(0,need_in,3)).shape[1] if "tcn.net.0.conv.weight" in state else need_in
    if need_in != have_in:
        raise RuntimeError(f"Checkpoint feature-dim mismatch: ckpt={have_in}, current={need_in}")
    model.load_state_dict(state, strict=False)
    model.eval()
    _ckpt_loaded = True

def ensure_ready():
    return True

@torch.no_grad()
def forecast_day_with_overrides(
    date_str,
    is_holiday: bool | None = None,
    is_event:   bool | None = None,
    use_calibrator: bool = True,
    window_days: int = CALIB_WINDOW_D,
    calib_percentile: int = 75,
    safety_buffer_pct: float = 3.0,
    enforce_floor: bool = True,
):
    if not _ckpt_loaded:
        set_checkpoint_from_folder("./outputs/dynamic")

    day_hours, X_b, b_next24, X_full = _safe_baseline_next24_override(date_str, ridge, is_holiday, is_event, tz=TZ)
    if use_calibrator:
        rvec = how_ratio_vector_for_date(date_str, window_days=window_days, clamp=CALIB_CLAMP, pct=calib_percentile)
        b_adj = (b_next24 * rvec[None, :]).astype("float32")
    else:
        b_adj = b_next24.astype("float32")

    floor = b_adj * (1.0 + max(0.0, float(safety_buffer_pct))/100.0) if safety_buffer_pct else b_adj
    end_hist = day_hours[0] - pd.Timedelta(hours=1)
    x_last_std, _ = _std_window_ending_at(end_hist, L, FEATURE_COLS, min_steps=128)
    xb = torch.from_numpy(x_last_std).to('cpu')
    bn = torch.from_numpy(b_adj).to('cpu')
    _, yhat, _ = model(xb, bn)
    yhat_np = np.nan_to_num(yhat.squeeze(0).detach().cpu().numpy(), 0.0, 0.0, 0.0)
    if enforce_floor:
        yhat_np = np.maximum(yhat_np, floor.squeeze(0))
    fc_df = pd.DataFrame({"forecast_mw": yhat_np, "baseline_mw": b_adj.squeeze(0)}, index=day_hours)
    return fc_df, X_full

def _safe_baseline_next24_override(date_str, ridge_model, is_holiday, is_event, tz=TZ):
    horizon_idx, day_wx, X_b_for_ridge, X_full = build_baseline_design_for_day(
        date_str, tz=tz, prefer_forecast=True,
        override_is_holiday=is_holiday, override_is_event=is_event
    )
    try:
        b_next24 = ridge_model.predict(X_b_for_ridge.values).astype('float32')[None, :]
    except Exception:
        b_next24 = np.zeros((1,24), dtype='float32')
    b_next24 = np.nan_to_num(b_next24, 0.0, 0.0, 0.0)
    return horizon_idx, X_b_for_ridge, b_next24, X_full
