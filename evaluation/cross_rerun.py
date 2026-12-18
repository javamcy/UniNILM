# -*- coding: utf-8 -*-
"""Cross-household evaluation of UniNILM: trained on UKDALE house1, tested on house5."""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import numpy as np, torch
from train_uninilm import UniNILM, NILMDataset, SEQ_LENGTH

H5 = os.environ.get('UKDALE_PATH', os.path.join(CODE, 'data', 'house_5_prepared.csv'))
OUT_DIR = os.path.join(CODE, 'results')
os.makedirs(OUT_DIR, exist_ok=True)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
APPS = ['dishwasher','hairdryer','kettle','microwave','toaster']
MD = os.path.join(CODE, 'trained_models')
CKPT = os.environ.get('UNINILM_UKDALE_CKPT', os.path.join(MD, 'uninilm_ukdale_week4.pt'))

# Use the entire house5 data as the test set
ds = NILMDataset(H5, seq_length=SEQ_LENGTH, split='test', train_size=40320, val_size=0, appliance_columns=APPS)
sel = np.arange(0, len(ds), SEQ_LENGTH)
print(f'house5 windows: {len(sel)} (covers {len(sel)*SEQ_LENGTH} steps)', flush=True)

def iter_preds(model, batch=64):
    with torch.no_grad():
        for i in range(0, len(sel), batch):
            idxs = sel[i:i+batch]
            ins, raws, tgts, poss, days = [], [], [], [], []
            for j in idxs:
                a,b,c,d,e = ds[int(j)]; ins.append(a); raws.append(b); tgts.append(c); poss.append(d); days.append(e)
            out,_,_,_ = model(torch.stack(ins).to(DEV), torch.stack(raws).to(DEV),
                              torch.stack(poss).to(DEV), torch.stack(days).to(DEV))
            yield out.float().cpu().numpy(), torch.stack(tgts).numpy()

def total_mae(model):
    """Per-appliance MAE, weighted by the number of valid samples of each appliance."""
    app_abs = np.zeros(len(APPS)); app_n = np.zeros(len(APPS))
    for pred, tgt in iter_preds(model):
        for b in range(pred.shape[0]):
            for k in range(len(APPS)):
                v = ~np.isnan(tgt[b, :, k])
                if v.any():
                    app_abs[k] += np.abs(pred[b, :, k][v] - tgt[b, :, k][v]).sum()
                    app_n[k] += v.sum()
    valid = app_n > 0
    for k, a in enumerate(APPS):
        if valid[k]:
            print(f'  {a:12s}: MAE={app_abs[k]/app_n[k]:6.2f}W  n={int(app_n[k])}', flush=True)
        else:
            print(f'  {a:12s}: not available in house5', flush=True)
    return app_abs[valid].sum() / app_n[valid].sum() if valid.any() else float('nan')

m = UniNILM(input_dim=1, n_appliances=len(APPS), d_model=64).to(DEV)
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
m.load_state_dict(ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck)
m.eval()

results = {'UniNILM': round(float(total_mae(m)), 2)}
print('\n===== Cross-household results (house1 -> house5) =====')
print(f'  UniNILM: MAE={results["UniNILM"]:.2f}W')
json.dump(results, open(os.path.join(OUT_DIR, 'cross_household_rerun.json'), 'w'), ensure_ascii=False, indent=2)
print('Saved -> cross_household_rerun.json')
