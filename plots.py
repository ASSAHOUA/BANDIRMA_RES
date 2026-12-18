from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

summary = pd.read_csv("data/summary_monthly_2025.csv")
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(summary["month"], summary["rev_baseline"] / 1e6, marker="o", label="Baseline")
ax.plot(summary["month"], summary["rev_model"] / 1e6, marker="o", label="Modèle")
ax.set_title("Revenu mensuel Bandirma RES (2025)")
ax.set_xlabel("Mois")
ax.set_ylabel("Millions TL")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(out_dir / "revenu_mensuel_2025.png", dpi=150)

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(summary["month"], summary["gain_tl"] / 1e3)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Gain net mensuel vs baseline (2025)")
ax.set_xlabel("Mois")
ax.set_ylabel("Milliers TL")
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(out_dir / "gain_mensuel_2025.png", dpi=150)
print("Graphiques enregistrés dans outputs/")
