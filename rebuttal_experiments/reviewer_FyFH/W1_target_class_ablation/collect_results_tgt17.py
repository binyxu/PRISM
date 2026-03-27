import pandas as pd, os

BASE = 'record'
DEFENSE_DIR = 'ttd_clip_gate_ema_clip_gamma'
ATTACKS = ['badnet','blended','bpp','ctrl','inputaware','lc','sig','ssba','wanet']

rows = []
for atk in ATTACKS:
    path = os.path.join(BASE, 'gtsrb_tgt17', f'gtsrb_{atk}_pr_001', 'defense', DEFENSE_DIR, 'gamma_sweep_df.csv')
    df = pd.read_csv(path)
    best = df.loc[(df['CA2'] - df['ASR']).idxmax()]
    rows.append({'attack': atk, 'CA2': round(float(best['CA2']),4), 'ASR': round(float(best['ASR']),4), 'gamma': round(float(best['gamma']),3)})

res = pd.DataFrame(rows)
res['CA/ASR'] = res.apply(lambda r: f"{r['CA2']:.4f}/{r['ASR']:.4f}", axis=1)
print('=== tgt17 (No entry, ~2.82%) ===')
print(res[['attack','CA/ASR','gamma']].to_string(index=False))
print()
print(f"Avg CA2: {res['CA2'].mean():.4f}  Avg ASR: {res['ASR'].mean():.4f}")
