# -*- coding: utf-8 -*-
"""UniNILM event-level ATP/ITP on the test set under calibrated thresholds
(thresholds read from onoff_calibrated.json)."""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import numpy as np, torch
from train_uninilm import UniNILM, NILMDataset, SEQ_LENGTH, APPLIANCE_NAMES

DATA = os.environ.get('AMPDS2_PATH', os.path.join(CODE, 'data', 'ampds2_aligned.csv'))
OUT_DIR = os.path.join(CODE, 'results')
os.makedirs(OUT_DIR, exist_ok=True)
CKPT = os.environ.get('UNINILM_AMPDS2_CKPT', os.path.join(CODE, 'trained_models', 'uninilm_ampds2_week4.pt'))
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAIN = VAL = 40320; MIN_EV = 5

ds = NILMDataset(DATA, seq_length=SEQ_LENGTH, split='test', train_size=TRAIN, val_size=VAL, appliance_columns=APPLIANCE_NAMES)
sel = np.arange(0, len(ds), SEQ_LENGTH)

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

def events(binary):
    out, s = [], None
    for i, v in enumerate(binary):
        if v and s is None: s=i
        elif not v and s is not None:
            if i-s >= MIN_EV: out.append((s,i))
            s=None
    if s is not None and len(binary)-s >= MIN_EV: out.append((s,len(binary)))
    return out

def ov(a,b): return max(0, min(a[1],b[1])-max(a[0],b[0]))

def atp_itp_for_app(model, k, th):
    atp=itp=miss=fpev=0
    for pred, tgt in iter_preds(model):
        for b in range(pred.shape[0]):
            p = pred[b,:,k]
            t = tgt[b,:,k]
            valid = ~np.isnan(t)
            p_on = (p>th)&valid; t_on = (t>th)&valid
            g_ev = events(t_on.astype(int)); p_ev = events(p_on.astype(int))
            used=set()
            for g in g_ev:
                best, best_ov = None, 0
                for pi,pe in enumerate(p_ev):
                    if pi in used: continue
                    o=ov(g,pe)
                    if o>best_ov: best,best_ov=pi,o
                if best is not None and best_ov>0:
                    ratio = best_ov/max(g[1]-g[0], p_ev[best][1]-p_ev[best][0])
                    used.add(best)
                    if ratio>=0.5: atp+=1
                    else: itp+=1
                else: miss+=1
            fpev += len(p_ev)-len(used)
    return atp,itp,miss,fpev

ths = json.load(open(os.path.join(OUT_DIR, 'onoff_calibrated.json')))
th_uni = {a: ths['UniNILM']['per'][a]['th'] for a in APPLIANCE_NAMES}

res = {}
m = UniNILM(input_dim=1, n_appliances=8, d_model=64).to(DEV)
ck = torch.load(CKPT, map_location='cpu', weights_only=False)
m.load_state_dict(ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck)
m.eval()

per = {}
for k, a in enumerate(APPLIANCE_NAMES):
    atp, itp, miss, fpev = atp_itp_for_app(m, k, th_uni[a])
    per[a] = {'atp': atp, 'itp': itp, 'miss': miss, 'fp_ev': fpev}
res['UniNILM'] = per
print('UniNILM done', flush=True)

json.dump(res, open(os.path.join(OUT_DIR, 'atp_itp_calibrated.json'), 'w'), ensure_ascii=False, indent=2)
atp=sum(per[a]['atp'] for a in APPLIANCE_NAMES)
itp=sum(per[a]['itp'] for a in APPLIANCE_NAMES)
miss=sum(per[a]['miss'] for a in APPLIANCE_NAMES)
fpev=sum(per[a]['fp_ev'] for a in APPLIANCE_NAMES)
print(f'UniNILM: ATP={atp} ITP={itp} Miss={miss} FP_ev={fpev} ATPrate={atp/(atp+itp+miss):.3f}', flush=True)
print('Saved', flush=True)
