"""
Collect target-class ablation results for GTSRB.
Defense: ttd_clip_gate_ema_clip_gamma
Metric: at the gamma with minimum ASR (ties broken by first occurrence = highest CA2),
        report CA2 and ASR.
"""
import os, csv
import pandas as pd

BASE = "record"
DEFENSE_DIR = "ttd_clip_gate_ema_clip_gamma"
TARGETS = [0, 23, 14, 25, 2]
TARGET_SIZES = {0: 211, 23: 511, 14: 781, 25: 1501, 2: 2251}
TARGET_PCT   = {0: "0.54%", 23: "1.30%", 14: "1.99%", 25: "3.82%", 2: "5.73%"}
ATTACKS = ["badnet", "blended", "bpp", "ctrl", "inputaware", "lc", "sig", "ssba", "wanet"]

rows = []
for tgt in TARGETS:
    for atk in ATTACKS:
        path = os.path.join(BASE, f"gtsrb_tgt{tgt}",
                            f"gtsrb_{atk}_pr_001", "defense",
                            DEFENSE_DIR, "gamma_sweep_df.csv")
        if not os.path.exists(path):
            print(f"MISSING: tgt{tgt} / {atk}")
            rows.append({"target": tgt, "n_samples": TARGET_SIZES[tgt],
                         "pct": TARGET_PCT[tgt], "attack": atk,
                         "CA2": None, "ASR": None, "gamma": None})
            continue

        df = pd.read_csv(path)
        # pick row with maximum CA2 - ASR
        best = df.loc[(df["CA2"] - df["ASR"]).idxmax()]
        rows.append({
            "target": tgt,
            "n_samples": TARGET_SIZES[tgt],
            "pct": TARGET_PCT[tgt],
            "attack": atk,
            "CA2": round(float(best["CA2"]), 4),
            "ASR": round(float(best["ASR"]), 4),
            "gamma": round(float(best["gamma"]), 3),
        })

result_df = pd.DataFrame(rows)

# ── 1. Combined CA/ASR table ───────────────────────────────────────────────
print("\n=== CA / ASR ===")
combined = result_df.copy()
combined["CA/ASR"] = combined.apply(
    lambda r: f"{r['CA2']:.4f}/{r['ASR']:.4f}" if r["CA2"] is not None else "N/A", axis=1
)
pivot = combined.pivot(index="target", columns="attack", values="CA/ASR")[ATTACKS]
pivot.index = [f"tgt{t} ({TARGET_PCT[t]}, n={TARGET_SIZES[t]})" for t in pivot.index]
print(pivot.to_string())

# ── 2. Per-target averages ─────────────────────────────────────────────────
print("\n=== Per-target average (mean over 9 attacks) ===")
avg = result_df.groupby("target")[["CA2", "ASR"]].mean().round(4)
avg["CA/ASR"] = avg.apply(lambda r: f"{r['CA2']:.4f}/{r['ASR']:.4f}", axis=1)
avg["n_samples"] = [TARGET_SIZES[t] for t in avg.index]
avg["pct"] = [TARGET_PCT[t] for t in avg.index]
avg = avg.loc[TARGETS]
print(avg[["n_samples", "pct", "CA2", "ASR", "CA/ASR"]].to_string())

# ── 3. Save to CSV ─────────────────────────────────────────────────────────
out_path = "rebuttal_stuff/tgt_ablation_results.csv"
result_df.to_csv(out_path, index=False)
print(f"\nFull results saved to {out_path}")

avg_path = "rebuttal_stuff/tgt_ablation_avg.csv"
avg.to_csv(avg_path)
print(f"Per-target averages saved to {avg_path}")
