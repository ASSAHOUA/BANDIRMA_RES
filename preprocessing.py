from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")

def detect_sep(path):
    first_line = path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()[0]
    return ";" if first_line.count(";") >= first_line.count(",") else ","

def load_epias_csv(pattern):
    files = sorted(DATA_DIR.glob(pattern))
    print(f"{pattern} -> {[f.name for f in files]}")
    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé pour : {pattern}")
    frames = [pd.read_csv(f, sep=detect_sep(f), encoding="utf-8-sig", dtype=str) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    date_col = next(c for c in df.columns if "tarih" in c.lower() or "date" in c.lower())
    time_col = next((c for c in df.columns if "saat" in c.lower() or "time" in c.lower()), None)
    if time_col:
        dt_raw = (df[date_col].fillna("").str.strip() + " " + df[time_col].fillna("").str.strip().str.slice(0, 5)).str.strip()
    else:
        dt_raw = df[date_col].fillna("").str.strip()
    dt = pd.to_datetime(dt_raw, format="%d.%m.%Y %H:%M", errors="coerce")
    if dt.isna().all():
        dt = pd.to_datetime(dt_raw, dayfirst=True, errors="coerce")
    df["dt"] = dt
    df = df.dropna(subset=["dt"]).drop_duplicates(subset=["dt"], keep="last").sort_values("dt")
    print(f"  lignes: {len(df)} | min: {df['dt'].min()} | max: {df['dt'].max()}")
    return df

def to_float(series):
    cleaned = (
        series.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")

def build_dataset():
    uretim = load_epias_csv("*uretim*.csv")
    ptf = load_epias_csv("*ptf*.csv")
    smf = load_epias_csv("*smf*.csv")

    wind_col = next(c for c in uretim.columns if "rüzgar" in c.lower() or "wind" in c.lower())
    ptf_col = next(c for c in ptf.columns if "ptf" in c.lower() or "tl/mwh" in c.lower())
    smf_col = next(c for c in smf.columns if "smf" in c.lower() or "tl/mwh" in c.lower())
    dir_col = next((c for c in smf.columns if "yön" in c.lower() or "direction" in c.lower()), None)

    df_u = pd.DataFrame({"dt": uretim["dt"], "wind_mwh": to_float(uretim[wind_col])})
    df_p = pd.DataFrame({"dt": ptf["dt"], "ptf": to_float(ptf[ptf_col])})
    df_s = pd.DataFrame({
        "dt": smf["dt"],
        "smf": to_float(smf[smf_col]),
        "system_dir": smf[dir_col].str.strip() if dir_col else np.nan,
    })

    merged = df_u.merge(df_p, on="dt", how="inner").merge(df_s, on="dt", how="inner")
    merged = merged[(merged["dt"] >= "2025-01-01 00:00") & (merged["dt"] <= "2025-12-31 23:00")]
    merged = merged.sort_values("dt").reset_index(drop=True)
    merged["hour"] = merged["dt"].dt.hour
    merged["dayofweek"] = merged["dt"].dt.dayofweek
    merged["month"] = merged["dt"].dt.month
    merged["wind_mwh"] = merged["wind_mwh"].interpolate(limit=3).clip(lower=0)

    out_path = DATA_DIR / "bandirma_2025_clean.csv"
    merged.to_csv(out_path, index=False)
    print(f"Lignes: {len(merged)} | NaN: {merged[['wind_mwh', 'ptf', 'smf']].isna().sum().to_dict()}")
    print(f"Fichier créé: {out_path}")

if __name__ == "__main__":
    build_dataset()