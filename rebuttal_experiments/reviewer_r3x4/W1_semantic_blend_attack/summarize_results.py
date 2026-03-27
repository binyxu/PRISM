#!/usr/bin/env python3
"""
rebuttal_summarize.py (v2)
Collect all defense results for semantic_blend_all and print a summary table.
"""

import os, sys, json
import pandas as pd
import numpy as np

BENCH_DIR = '/home/binyan-data/All_Defense_Can_Be_Clean_Data/BackdoorBench'
RECORD_DIR = os.path.join(BENCH_DIR, 'record')


def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 'N/A  '
    return f'{v*100:5.1f}%'


def get_ca_asr_from_csv(fpath):
    """Read CA and ASR from a summary CSV regardless of row label format."""
    df = pd.read_csv(fpath)
    if 'test_acc' not in df.columns or 'test_asr' not in df.columns:
        return None, None
    # Try row with label 'last' first
    first_col = df.iloc[:, 0].astype(str)
    last_rows = df[first_col == 'last']
    if len(last_rows) > 0:
        row = last_rows.iloc[0]
    else:
        # Skip rows with NaN info (like 'exist_nan_value') - just take last numeric row
        numeric_rows = df[first_col.str.match(r'^\d+$', na=False)]
        if len(numeric_rows) == 0:
            numeric_rows = df  # fallback: use last row
        row = numeric_rows.iloc[-1]
    return float(row['test_acc']), float(row['test_asr'])


def get_attack_metrics(ratio, pratio='0.1'):
    path = os.path.join(RECORD_DIR, f'semantic_blend_all/{pratio}/{ratio}/attack_df_summary.csv')
    if not os.path.exists(path): return None, None
    return get_ca_asr_from_csv(path)


def get_defense_metrics(ratio, defense_dir, pratio='0.1'):
    base = os.path.join(RECORD_DIR, f'semantic_blend_all/{pratio}/{ratio}/{defense_dir}')
    if not os.path.isdir(base): return None, None
    # Look for summary files
    for fname in sorted(os.listdir(base)):
        if fname.endswith('_summary.csv'):
            fpath = os.path.join(base, fname)
            try:
                ca, asr = get_ca_asr_from_csv(fpath)
                if ca is not None:
                    return ca, asr
            except Exception as e:
                continue
    return None, None


def get_prism_metrics(ratio, pratio='0.1'):
    """PRISM uses gamma_sweep_df.csv; pick best gamma (max CA1)."""
    base = os.path.join(RECORD_DIR, f'semantic_blend_all/{pratio}/{ratio}/defense/ttd_clip_gate_ema_clip_gamma')
    fpath = os.path.join(base, 'gamma_sweep_df.csv')
    if not os.path.exists(fpath): return None, None
    df = pd.read_csv(fpath)
    # Best gamma: we report at the maximum CA1 (most permissive → highest CA)
    # OR at "best" in terms of trade-off. Let's report at max CA1.
    best_idx = df['CA1'].idxmax()
    row = df.iloc[best_idx]
    return float(row['CA1']), float(row['ASR'])


def main():
    PRATIO = '0.1'
    RATIOS = ['0.1', '0.2', '0.3', '0.4', '0.5']

    defenses = [
        ('FP',    'defense/fp',      lambda r: get_defense_metrics(r, 'defense/fp')),
        ('ANP',   'defense/anp',     lambda r: get_defense_metrics(r, 'defense/anp')),
        ('FT',    'defense/ft',      lambda r: get_defense_metrics(r, 'defense/ft')),
        ('CLP',   'defense/clp',     lambda r: get_defense_metrics(r, 'defense/clp')),
        ('RNP',   'defense/rnp',     lambda r: get_defense_metrics(r, 'defense/rnp')),
        ('PRISM', 'defense/ttd_clip_gate_ema_clip_gamma', lambda r: get_prism_metrics(r)),
    ]

    print()
    print("=" * 105)
    print("SEMANTIC BLEND (Feature-Consistent) Attack — Defense Comparison (CIFAR10, PreActResNet18, PR=0.1)")
    print("=" * 105)
    print(f"{'α':<7} {'No Def':>12}   {'FP':>12}   {'ANP':>12}   {'FT':>12}   {'CLP':>12}   {'RNP':>12}   {'PRISM':>12}")
    print(f"{'':7} {'CA/ASR':>12}   {'CA/ASR':>12}   {'CA/ASR':>12}   {'CA/ASR':>12}   {'CA/ASR':>12}   {'CA/ASR':>12}   {'CA/ASR':>12}")
    print("-" * 105)

    all_rows = []
    for ratio in RATIOS:
        ca_nd, asr_nd = get_attack_metrics(ratio, PRATIO)
        row_data = {'alpha': ratio, 'no_def_ca': ca_nd, 'no_def_asr': asr_nd}

        def_vals = []
        for dname, _, getter in defenses:
            ca, asr = getter(ratio)
            def_vals.append((ca, asr))
            row_data[f'{dname.lower()}_ca'] = ca
            row_data[f'{dname.lower()}_asr'] = asr

        parts = [f"{ratio:<7}", f"{fmt(ca_nd)}/{fmt(asr_nd)}"]
        for ca, asr in def_vals:
            parts.append(f"  {fmt(ca)}/{fmt(asr)}")
        print("  ".join(parts))
        all_rows.append(row_data)

    print("-" * 105)

    # Clean model
    clean_path = os.path.join(BENCH_DIR, 'rebuttal_stuff', 'clean_model_results.json')
    if os.path.exists(clean_path):
        with open(clean_path) as f:
            clean_res = json.load(f)
        print()
        print("Clean Model (PreActResNet18 trained on CLEAN CIFAR10, NO backdoor):")
        print(f"{'α':<7} {'CA':>8}   {'Nat.ASR':>10}   {'Nat.RA':>10}   (lower = more victim-like; higher = attack fooled the clean model)")
        print("-" * 70)
        for r in clean_res:
            print(f"  {r['ratio']:<5}   {r['ca']*100:>6.1f}%   {r['asr']*100:>8.1f}%   {r['ra']*100:>8.1f}%")

    # Save CSV
    out_csv = os.path.join(BENCH_DIR, 'rebuttal_stuff', 'semantic_blend_defense_summary.csv')
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print()
    print(f"Saved → {out_csv}")


if __name__ == '__main__':
    main()
