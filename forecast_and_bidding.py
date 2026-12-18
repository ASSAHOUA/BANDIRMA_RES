from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path("data/bandirma_2025_clean.csv")

def run_simulation():
    df = pd.read_csv(DATA_PATH, parse_dates=["dt"]).sort_values("dt").reset_index(drop=True)

    df["bid_baseline"] = df["wind_mwh"].shift(24).bfill()
    hist_mean = df["wind_mwh"].shift(1).rolling(168, min_periods=24).mean()
    df["bid_model"] = (0.7 * df["wind_mwh"].shift(24) + 0.3 * hist_mean).bfill()

    def revenue(bid_col):
        imbalance = df["wind_mwh"] - df[bid_col]
        settlement = np.where(imbalance >= 0, df["ptf"], np.minimum(df["ptf"], df["smf"]))
        return df[bid_col] * df["ptf"] + imbalance * settlement

    df["rev_baseline"] = revenue("bid_baseline")
    df["rev_model"] = revenue("bid_model")

    total_base = df["rev_baseline"].sum()
    total_model = df["rev_model"].sum()
    gain = total_model - total_base
    gain_pct = (gain / abs(total_base)) * 100 if total_base else 0.0

    mae_base = (df["wind_mwh"] - df["bid_baseline"]).abs().mean()
    mae_model = (df["wind_mwh"] - df["bid_model"]).abs().mean()

    print(f"Production totale 2025 : {df['wind_mwh'].sum():,.2f} MWh")
    print(f"MAE baseline           : {mae_base:.3f} MWh")
    print(f"MAE modèle             : {mae_model:.3f} MWh")
    print(f"Revenu baseline (TL)   : {total_base:,.2f}")
    print(f"Revenu modèle (TL)     : {total_model:,.2f}")
    print(f"Gain net (TL)          : {gain:+,.2f} ({gain_pct:+.2f}%)")

    monthly = df.groupby("month")[["wind_mwh", "rev_baseline", "rev_model"]].sum()
    monthly["gain_tl"] = monthly["rev_model"] - monthly["rev_baseline"]
    monthly.to_csv("data/summary_monthly_2025.csv")
    print("Résumé mensuel enregistré : data/summary_monthly_2025.csv")

if __name__ == "__main__":
    run_simulation()