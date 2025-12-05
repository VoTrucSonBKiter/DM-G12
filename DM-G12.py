import pandas as pd
import numpy as np
import os
import json

# ----------------- User-configurable parameters -----------------
# Sequence length (sliding window)
SEQ_LEN = 120
# Number of past years to keep (set to None to keep all data)
USE_LAST_N_YEARS = None
# Base features to include
FEATURES = ["Open", "High", "Low", "Close", "Volume"]
# We'll compute technical indicators and append to FEATURES
INDICATORS = ["EMA10", "EMA20", "EMA50", "RSI14", "MACD", "MACD_signal", "MACD_hist", "BB_upper", "BB_lower", "BB_width", "ATR14", "OBV"]
# Preferred target column (use 'Adj Close' when available)
TARGET_PREFERRED = ["Adj Close", "Close"]
# Output files
OUT_SEQUENCE_FILE = "sequences.npz"
OUT_NORM_FILE = "norm_params.json"
# -----------------------------------------------------------------

# Find CSV
possible_paths = ["./AAPL.csv", "./stocks/AAPL.csv", "AAPL.csv"]
csv_path = None
for p in possible_paths:
	if os.path.exists(p):
		csv_path = p
		break

if csv_path is None:
	print("Dataset not available")
	raise SystemExit(1)

df = pd.read_csv(csv_path)

# Ensure Date exists and is datetime
if "Date" in df.columns:
	df["Date"] = pd.to_datetime(df["Date"])
	df = df.sort_values("Date").reset_index(drop=True)

# Optionally filter last N years
if USE_LAST_N_YEARS is not None and "Date" in df.columns:
	try:
		cutoff = df["Date"].max() - pd.DateOffset(years=USE_LAST_N_YEARS)
		df = df[df["Date"] >= cutoff].reset_index(drop=True)
		print(f"Filtered to last {USE_LAST_N_YEARS} years -> {len(df)} rows")
	except Exception:
		pass

# Choose target column
target_col = None
for cand in TARGET_PREFERRED:
	if cand in df.columns:
		target_col = cand
		break
if target_col is None:
	raise ValueError(f"None of preferred target columns found: {TARGET_PREFERRED}")

# Check feature columns exist
for col in FEATURES:
	if col not in df.columns:
		raise ValueError(f"Missing required column: {col}")

# Keep Date, features, and target (if target not already in features it's fine)
# Compute technical indicators and append to df
def compute_indicators(df):
	df = df.copy()
	# EMAs
	df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
	df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
	df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

	# RSI (14)
	delta = df["Close"].diff()
	gain = delta.where(delta > 0, 0.0)
	loss = -delta.where(delta < 0, 0.0)
	avg_gain = gain.rolling(window=14, min_periods=14).mean()
	avg_loss = loss.rolling(window=14, min_periods=14).mean()
	rs = avg_gain / (avg_loss.replace(0, np.nan))
	df["RSI14"] = 100 - (100 / (1 + rs))

	# MACD (12,26,9)
	ema12 = df["Close"].ewm(span=12, adjust=False).mean()
	ema26 = df["Close"].ewm(span=26, adjust=False).mean()
	macd = ema12 - ema26
	macd_signal = macd.ewm(span=9, adjust=False).mean()
	df["MACD"] = macd
	df["MACD_signal"] = macd_signal
	df["MACD_hist"] = macd - macd_signal

	# Bollinger Bands (20,2)
	ma20 = df["Close"].rolling(window=20).mean()
	std20 = df["Close"].rolling(window=20).std()
	df["BB_upper"] = ma20 + 2 * std20
	df["BB_lower"] = ma20 - 2 * std20
	df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / ma20

	# ATR(14)
	high_low = df["High"] - df["Low"]
	high_prev = (df["High"] - df["Close"].shift(1)).abs()
	low_prev = (df["Low"] - df["Close"].shift(1)).abs()
	tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
	df["ATR14"] = tr.rolling(window=14).mean()

	# OBV
	obv = [0]
	for i in range(1, len(df)):
		if df.loc[df.index[i], "Close"] > df.loc[df.index[i - 1], "Close"]:
			obv.append(obv[-1] + df.loc[df.index[i], "Volume"])
		elif df.loc[df.index[i], "Close"] < df.loc[df.index[i - 1], "Close"]:
			obv.append(obv[-1] - df.loc[df.index[i], "Volume"])
		else:
			obv.append(obv[-1])
	df["OBV"] = obv

	return df


df = compute_indicators(df)

# Build list of columns to keep (Date + base FEATURES + computed indicators + target if not already)
cols_to_keep = [c for c in ["Date"] + FEATURES + INDICATORS + ([target_col] if target_col not in FEATURES else []) if c in df.columns]
df = df[cols_to_keep].copy()

# Drop rows with missing values in features or target
drop_cols = FEATURES + [target_col]
df = df.dropna(subset=drop_cols).reset_index(drop=True)

# Prepare for min-max: include features AND target so we can invert target if needed
FEATURES = FEATURES + [f for f in INDICATORS if f in df.columns]
scale_cols = FEATURES[:]  # copy
if target_col not in scale_cols:
	scale_cols.append(target_col)

# Compute min/max and avoid division by zero
min_vals = df[scale_cols].min()
max_vals = df[scale_cols].max()
range_vals = max_vals - min_vals
# Replace zeros in range with 1 to avoid division by zero (constant column)
range_vals[range_vals == 0] = 1.0

print("min_vals",min_vals)
print("max_vals",max_vals)

df_norm = df.copy()
df_norm[scale_cols] = (df[scale_cols] - min_vals) / range_vals

print("df_norm",df_norm[scale_cols])

def create_sequences(data, features, seq_len=SEQ_LEN, target_col=target_col):
	X = []
	y = []
	arr = data[features].values
	target = data[target_col].values
	n_rows = len(data)
	if n_rows <= seq_len:
		return np.empty((0, seq_len, len(features))), np.empty((0,))
	for i in range(n_rows - seq_len):
		X.append(arr[i : i + seq_len])
		y.append(target[i + seq_len])
	return np.array(X), np.array(y)

X, y = create_sequences(df_norm, FEATURES, seq_len=SEQ_LEN, target_col=target_col)

if X.shape[0] == 0:
	print(f"Not enough samples to create sequences. Need > SEQ_LEN ({SEQ_LEN}) rows after filtering.")
	raise SystemExit(1)

# Time-based train/test split: first 80% train, last 20% test
split_idx = int(len(X) * 0.8)
if split_idx == 0:
	split_idx = 1

X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Total samples: {len(X)}, Train: {len(X_train)}, Test: {len(X_test)}")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# Save sequences in single compressed file
np.savez_compressed(OUT_SEQUENCE_FILE, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

# Save normalization params (min/max) so user can inverse-transform later
norm_params = {col: {"min": float(min_vals[col]), "max": float(max_vals[col])} for col in scale_cols}
with open(OUT_NORM_FILE, "w", encoding="utf-8") as f:
	json.dump({"scale_cols": scale_cols, "params": norm_params, "features": FEATURES, "target": target_col}, f, indent=2)

print(f"Saved sequences to {OUT_SEQUENCE_FILE} and normalization to {OUT_NORM_FILE}")