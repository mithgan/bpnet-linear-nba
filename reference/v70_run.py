# Auto-extracted from AnatoGNN_v70_UnifiedBaselines.ipynb -- do not edit by hand.
# Run: python3 -u reference/v70_run.py


# ============================================================================
# ---- notebook code cell 1 ----
# ============================================================================
# ============================== Imports and configuration ==============================
import os, json, time, warnings, gc, math
from collections import defaultdict
import numpy as np
import pandas as pd

# tree libs BEFORE torch (v59 OpenMP lesson)
from catboost import CatBoostClassifier
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print('WARNING: xgboost missing -> XGBoost row skipped.  pip install xgboost')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from tqdm import tqdm

warnings.filterwarnings('ignore')
DATA_DIR = os.environ.get('BPNET_DATA_DIR', 'data')
OUTPUT_DIR = os.environ.get('BPNET_OUTPUT_DIR', 'v70_outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)
def p(f): return os.path.join(DATA_DIR, f)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'; USE_GPU = (DEVICE == 'cuda')
torch.manual_seed(42)
print('device:', DEVICE, (torch.cuda.get_device_name(0) if USE_GPU else ''))

BODY_PART_TO_ID = {'Abdomen/Core':0,'Achilles':1,'Ankle':2,'Arm/Elbow':3,'Back':4,'Calf':5,
 'Foot':6,'Groin/Adductor':7,'Hamstring':8,'Hand/Wrist':9,'Head/Face/Neck':10,'Heel':11,
 'Hip':12,'Knee':13,'Leg/Shin':14,'Quadriceps':15,'Shoulder':16,'Other':17}
ID_TO_BODY_PART = {v: k for k, v in BODY_PART_TO_ID.items()}
N_LABELS = 18

CONFIDENCE_KEEP = {'official','high','medium'}
Y_NEXT_DAYS = 7; DAYS_SINCE_CAP = 730
MIN_VAL_SUPPORT = 10; MIN_TRAIN_POS = 5; WIN_THRESH = 0.005

# ---- SEEDS: the point of this notebook. Same treatment for every family. ----
SEEDS_NEURAL = [42, 1, 2]
SEEDS_TREE   = [42, 1, 2]     # set to [42] to cut runtime roughly in half
RUN_EBBS     = True           # the most expensive row; False drops it
N_BOOTSTRAP  = 1000

# ---- frozen hyperparameters (unchanged from v60/v62/v63/v64) ----
DROPOUT = 0.5; WEIGHT_DECAY = 1e-3; GRAD_CLIP = 0.5; LR_NN = 1e-3
PATIENCE = 3; MAX_EPOCHS = 12; BATCH_SIZE = 256; ALPHA = 0.5; NUM_WORKERS = 2
EMBED = 64
SEASON_WEIGHTS = {2017:0.50, 2018:0.65, 2019:0.80, 2020:1.0, 2021:1.0, 2022:1.0, 2023:1.0}

CB_PARAMS = dict(iterations=400, depth=5, learning_rate=0.05, l2_leaf_reg=5.0, subsample=0.8,
 min_data_in_leaf=10, bootstrap_type='Bernoulli', grow_policy='SymmetricTree', eval_metric='AUC',
 loss_function='Logloss', task_type='CPU', thread_count=-1,
 allow_writing_files=False, verbose=False)          # random_seed injected per run
CB_EARLY_STOP = 40
XGB_PARAMS = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.7,
 colsample_bytree=0.7, reg_lambda=10.0, min_child_weight=10, tree_method='hist',
 eval_metric='auc', verbosity=0)                    # random_state injected per run
XGB_EARLY_STOP = 40
LR_MAX_ITER = 500
LP_ALPHA = 0.15; LP_ITERS = 3; N_OOF_FOLDS = 3
PLR_N_FREQ = 8; PLR_SIGMA = 0.05; PLR_D_OUT = 2

# METIC-style transformer (matches the paper's Table 3 training row)
K_GAMES = 20
MT_DMODEL = 64; MT_HEADS = 4; MT_LAYERS = 3; MT_FF = 128
TRAIN_CFG = {
    'default': dict(epochs=MAX_EPOCHS, lr=LR_NN,  warmup=0.0, patience=PATIENCE, dropout=DROPOUT),
    'metic':   dict(epochs=30,         lr=3e-4,   warmup=0.1, patience=6,        dropout=0.2),
}

VAL_SCHEDULE = [
 {'name':'2020-21','train':['2017-18','2018-19','2019-20']},
 {'name':'2021-22','train':['2017-18','2018-19','2019-20','2020-21']},
 {'name':'2022-23','train':['2017-18','2018-19','2019-20','2020-21','2021-22']},
 {'name':'2023-24','train':['2017-18','2018-19','2019-20','2020-21','2021-22','2022-23']}]
for s in VAL_SCHEDULE: s['val'] = [s['name']]
FINAL_SPLIT = '2023-24'      # the split used for the paired bootstrap

print('Config loaded. neural seeds', SEEDS_NEURAL, '| tree seeds', SEEDS_TREE)

# ============================================================================
# ---- notebook code cell 2 ----
# ============================================================================
# ============================ Data pipeline (identical to v66) ============================
games = pd.read_csv(p('game_level_stats_2015_2025.csv'))
games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
ALL_SEASONS = ['2017-18','2018-19','2019-20','2020-21','2021-22','2022-23','2023-24']
games = games[games['SEASON'].isin(ALL_SEASONS)].reset_index(drop=True)
games['SEASON_YEAR'] = games['SEASON'].apply(lambda s: int(s.split('-')[0]))
games = games.sort_values(['PLAYER_ID','GAME_DATE']).reset_index(drop=True)

inj = pd.read_csv(p('injuries_derived.csv'))
inj = inj[(inj['body_part'].notna()) & (inj['body_part'] != 'Unknown')].copy()
inj = inj[inj['body_part_confidence'].isin(CONFIDENCE_KEEP)].copy()
inj = inj.rename(columns={'absence_start':'injured_date'})
inj['injured_date'] = pd.to_datetime(inj['injured_date'])
inj['body_part_id'] = inj['body_part'].map(BODY_PART_TO_ID).astype(int)
print(f'Games: {len(games):,}   Injuries (FILT): {len(inj):,}')

inj_by_player = defaultdict(list)
for _, row in inj.iterrows():
    inj_by_player[row['player_id']].append((row['injured_date'], int(row['body_part_id'])))
for pid in inj_by_player: inj_by_player[pid].sort()

season_end_date = {}
for sy in sorted(games['SEASON_YEAR'].unique()):
    season_end_date[sy] = games.loc[games['SEASON_YEAR'] == sy, 'GAME_DATE'].max()

# ---- y_next: injury at this body part within 7 days after the target game ----
y_next = np.zeros((len(games), N_LABELS), dtype=np.uint8)
for i, row in tqdm(games.iterrows(), total=len(games), desc='y_next'):
    pid = row['PLAYER_ID']; gd = row['GAME_DATE']; cutoff = gd + pd.Timedelta(days=Y_NEXT_DAYS)
    if pid not in inj_by_player: continue
    for d, bp in inj_by_player[pid]:
        if d <= gd: continue
        if d <= cutoff: y_next[i, bp] = 1
        else: break

# ---- y_season (paper: y_pre): the single game immediately preceding each within-season injury ----
games_by_player = {}
for pid, group in games.groupby('PLAYER_ID', sort=False):
    games_by_player[pid] = (group.reset_index().rename(columns={'index':'orig_idx'})
                            [['orig_idx','GAME_DATE','SEASON_YEAR']].values)
y_season = np.zeros((len(games), N_LABELS), dtype=np.uint8)
for pid, gms in tqdm(games_by_player.items(), desc='y_pre'):
    if pid not in inj_by_player: continue
    for d, bp in inj_by_player[pid]:
        sy_i = None
        for sy, end_d in season_end_date.items():
            if pd.Timestamp(f'{sy}-09-01') <= d <= end_d: sy_i = sy; break
        if sy_i is None: continue
        latest = None
        for oi, gd, sy in gms:
            if sy != sy_i: continue
            if gd >= d: break
            latest = int(oi)
        if latest is not None: y_season[latest, bp] = 1

# ---- per-body-part anatomical features ----
inj_count_raw = np.zeros((len(games), N_LABELS), dtype=np.float32)
days_since_raw = np.full((len(games), N_LABELS), 9999.0, dtype=np.float32)
for i, row in tqdm(games.iterrows(), total=len(games), desc='anat feats'):
    pid = row['PLAYER_ID']; gd = row['GAME_DATE']
    if pid not in inj_by_player: continue
    for d, bp in inj_by_player[pid]:
        if d >= gd: break
        inj_count_raw[i, bp] += 1; days_since_raw[i, bp] = (gd - d).days
inj_count_log = np.log1p(inj_count_raw).astype(np.float32)
days_log = np.log1p(np.minimum(days_since_raw, DAYS_SINCE_CAP)).astype(np.float32)
BP_ONEHOT = np.eye(N_LABELS, dtype=np.float32); F_ANAT = 2 + N_LABELS

drop_cols = ['PLAYER_ID','PLAYER_NAME','GAME_ID','GAME_DATE','SEASON','TEAM_ABBREVIATION',
 'OPPONENT_TEAM_ABBREVIATION','MATCHUP','WL','BIRTHDATE','DRAFT_YEAR','DRAFT_NUMBER',
 'SEASON_ID','TEAM_ID','SEASON_YEAR']
feature_cols = [c for c in games.columns if c not in drop_cols and c not in ('POSITION','COUNTRY')]
games['HOME_AWAY'] = games['HOME_AWAY'].map({'home':1,'away':0}).fillna(0).astype(int)
games['IS_BACK_TO_BACK'] = games['IS_BACK_TO_BACK'].astype(int)
tab_X = games[feature_cols].fillna(0).values.astype(np.float32); TAB_DIM = tab_X.shape[1]
sample_weights = np.ones(len(games), dtype=np.float32)
for i, sy in enumerate(games['SEASON_YEAR'].values):
    sample_weights[i] = SEASON_WEIGHTS.get(sy, 1.0)

# ---- longitudinal window for the METIC-style transformer ----
prev_idx = np.full((len(games), K_GAMES), -1, dtype=np.int64)
for pid, positions in tqdm(games.groupby('PLAYER_ID', sort=False).indices.items(), desc='seq map'):
    positions = np.sort(positions)
    for j in range(len(positions)):
        lo = max(0, j - K_GAMES); prev = positions[lo:j]; L = len(prev)
        if L > 0: prev_idx[positions[j], K_GAMES - L:] = prev

def split_idx(split):
    tr = np.where(games['SEASON'].isin(split['train']).values)[0]
    vl = np.where(games['SEASON'].isin(split['val']).values)[0]
    hm = (games['SEASON'].values == split['train'][-1])
    return tr[~hm[tr]], tr[hm[tr]], vl        # inner, hold, val

def macro_auc(yt, yp, ms=MIN_VAL_SUPPORT):
    a = []
    for i in range(N_LABELS):
        n = yt[:, i].sum()
        if n < ms or n == len(yt): continue
        a.append(roc_auc_score(yt[:, i], yp[:, i]))
    return float(np.mean(a)) if a else float('nan')

def precision_at_topk(yt, yp, k_pct=0.01):
    s = yp.reshape(-1); l = yt.reshape(-1)
    k = max(1, int(len(s) * k_pct)); thr = np.sort(s)[-k]; sel = s >= thr
    return float(l[sel].sum() / sel.sum()) if sel.sum() else 0.0

print(f'TAB_DIM={TAB_DIM}  F_ANAT={F_ANAT}  K_GAMES={K_GAMES}')
print(f'y_next positives: {y_next.sum():,}   y_pre positives: {y_season.sum():,}')

# ============================================================================
# ---- notebook code cell 4 ----
# ============================================================================
# ============================== Shared scoring helpers ==============================
def score_seeds(vl, vps):
    '''vps: list of (pn, ps) probability matrices, one per seed.
    Returns per-seed AUCs, the mean-of-AUCs, and the AUC-of-mean-predictions.'''
    per = []
    for pn, ps in vps:
        per.append({'y_next': macro_auc(y_next[vl], pn),
                    'y_season': macro_auc(y_season[vl], ps),
                    'p_at_1pct_next': precision_at_topk(y_next[vl], pn, 0.01)})
    mn = np.mean([v[0] for v in vps], axis=0)
    ms = np.mean([v[1] for v in vps], axis=0)
    return {
        'per_seed': per,
        'mean_auc': {k: float(np.mean([d[k] for d in per])) for k in per[0]},
        'seed_std': {k: float(np.std([d[k] for d in per])) for k in per[0]},
        'ens_auc': {'y_next': macro_auc(y_next[vl], mn),
                    'y_season': macro_auc(y_season[vl], ms),
                    'p_at_1pct_next': precision_at_topk(y_next[vl], mn, 0.01)},
        'ens_pred': (mn.astype(np.float32), ms.astype(np.float32)),
    }

def report(model, split_name, sc):
    m, e = sc['mean_auc'], sc['ens_auc']
    print(f'    {split_name}  mean-of-AUC {m["y_next"]:.4f}/{m["y_season"]:.4f}   '
          f'ens {e["y_next"]:.4f}/{e["y_season"]:.4f}   '
          f'(ens-mean {e["y_next"]-m["y_next"]:+.4f}/{e["y_season"]-m["y_season"]:+.4f})')
print('Scoring helpers defined.')

# ============================================================================
# ---- notebook code cell 5 ----
# ============================================================================
# ============================== Neural models ==============================
class PLREmbedding(nn.Module):
    def __init__(self, n_features, n_freq=PLR_N_FREQ, sigma=PLR_SIGMA, d_out=PLR_D_OUT):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(n_features, n_freq) * sigma)
        self.lin = nn.Linear(2 * n_freq, d_out); self.n_features = n_features; self.d_out = d_out
    def forward(self, x):
        v = 2 * np.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        per = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)
        return F.relu(self.lin(per)).reshape(x.shape[0], self.n_features * self.d_out)

ANATOMICAL_EDGES = [('Hip','Groin/Adductor'),('Hip','Quadriceps'),('Hip','Hamstring'),('Hip','Back'),
 ('Quadriceps','Knee'),('Quadriceps','Groin/Adductor'),('Hamstring','Knee'),('Hamstring','Calf'),
 ('Knee','Calf'),('Knee','Leg/Shin'),('Knee','Ankle'),('Calf','Achilles'),('Calf','Ankle'),
 ('Achilles','Ankle'),('Achilles','Heel'),('Ankle','Foot'),('Ankle','Leg/Shin'),('Foot','Heel'),
 ('Groin/Adductor','Abdomen/Core'),('Shoulder','Arm/Elbow'),('Shoulder','Back'),
 ('Arm/Elbow','Hand/Wrist'),('Back','Abdomen/Core'),('Abdomen/Core','Hip'),
 ('Head/Face/Neck','Shoulder'),('Head/Face/Neck','Back')]
_pairs = list({tuple(sorted((BODY_PART_TO_ID[a], BODY_PART_TO_ID[b]))) for a, b in ANATOMICAL_EDGES})
_dir = []
for a, b in _pairs: _dir += [(a, b), (b, a)]
_dir += [(i, i) for i in range(N_LABELS)]                 # self-loops
EDGE_INDEX = torch.tensor(_dir, dtype=torch.long).t().contiguous()
print(f'anatomical graph: {N_LABELS} nodes, {len(_pairs)} undirected edges, +{N_LABELS} self-loops')

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, edge_index, dropout=DROPOUT):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False); self.a = nn.Linear(2 * out_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout); self.register_buffer('edge_index', edge_index)
    def forward(self, h):
        B, Nn, _ = h.shape; Wh = self.W(h); src, dst = self.edge_index[0], self.edge_index[1]
        e = self.a(torch.cat([Wh[:, src, :], Wh[:, dst, :]], dim=-1)).squeeze(-1)
        e = F.leaky_relu(e, 0.2)
        ee = torch.exp(e - e.max(dim=1, keepdim=True).values)
        den = torch.zeros(B, Nn, device=h.device).scatter_add_(1, dst.unsqueeze(0).expand(B, -1), ee)
        al = ee / (den.gather(1, dst.unsqueeze(0).expand(B, -1)) + 1e-12); al = self.dropout(al)
        msg = Wh[:, src, :] * al.unsqueeze(-1)
        out = torch.zeros(B, Nn, Wh.shape[-1], device=h.device)
        return F.elu(out.scatter_add_(1, dst.view(1, -1, 1).expand(B, -1, Wh.shape[-1]), msg))

class TwoStream(nn.Module):
    '''mode: mlp | plr | gat | linear.  "linear" removes every ReLU, so the model is an affine
    function of its inputs while keeping the broadcast fusion and the shared per-body-part head.'''
    def __init__(self, tab_dim, mode='mlp', embed_dim=EMBED):
        super().__init__()
        if mode == 'plr':
            self.tab_mlp = nn.Sequential(PLREmbedding(tab_dim),
                nn.Linear(tab_dim * PLR_D_OUT, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                nn.Linear(128, embed_dim))
        elif mode == 'linear':
            self.tab_mlp = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(tab_dim, embed_dim))
        else:
            self.tab_mlp = nn.Sequential(nn.Linear(tab_dim, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                                         nn.Linear(128, embed_dim))
        if mode in ('mlp', 'plr'):
            self.node = nn.Sequential(nn.Linear(F_ANAT, embed_dim), nn.ReLU(), nn.Dropout(DROPOUT))
        elif mode == 'linear':
            self.node = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(F_ANAT, embed_dim))
        elif mode == 'gat':
            self.node = nn.Sequential(GATLayer(F_ANAT, embed_dim, EDGE_INDEX),
                                      GATLayer(embed_dim, embed_dim, EDGE_INDEX))
        else: raise ValueError(mode)
        if mode == 'linear':
            self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(embed_dim * 2, 2))
        else:
            self.head = nn.Sequential(nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                      nn.Linear(32, 2))
    def forward(self, anat, tab):
        a = self.node(anat); t = self.tab_mlp(tab)
        tb = t.unsqueeze(1).expand(t.shape[0], N_LABELS, -1)
        return self.head(torch.cat([a, tb], dim=-1))

class FlatMLP(nn.Module):
    '''Control: concatenate everything, one shared bottleneck, 36 logits.'''
    def __init__(self, tab_dim, hidden=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(tab_dim + N_LABELS * F_ANAT, hidden), nn.ReLU(),
                                 nn.Dropout(DROPOUT), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Dropout(DROPOUT), nn.Linear(hidden, 2 * N_LABELS))
    def forward(self, anat, tab):
        B = tab.shape[0]
        return self.mlp(torch.cat([tab, anat.reshape(B, -1)], dim=-1)).reshape(B, N_LABELS, 2)

class METICStyle(nn.Module):
    '''Bidirectional encoder over the player's last K games (Cohan et al. 2021, reimplemented).'''
    def __init__(self, dropout, d_model=MT_DMODEL, nhead=MT_HEADS, layers=MT_LAYERS, ff=MT_FF):
        super().__init__()
        self.game_proj = nn.Linear(TAB_DIM, d_model)
        self.hist_proj = nn.Linear(N_LABELS * 2, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, K_GAMES + 3, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff, dropout=dropout,
                                         batch_first=True, activation='relu')
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, N_LABELS * 2))
    def forward(self, cur, seq, smask, hist):
        B = cur.shape[0]
        cls = self.cls.expand(B, -1, -1)
        h = self.hist_proj(hist).unsqueeze(1)
        x = torch.cat([cls, h, self.game_proj(seq), self.game_proj(cur).unsqueeze(1)], dim=1)
        x = x + self.pos[:, :K_GAMES + 3]
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=cur.device), ~smask,
                         torch.zeros(B, 1, dtype=torch.bool, device=cur.device)], dim=1)
        return self.head(self.enc(x, src_key_padding_mask=pad)[:, 0]).reshape(B, N_LABELS, 2)

class AnatDS(Dataset):
    def __init__(self, idx, tabX, ic, ds, need_seq=False):
        self.idx = np.array(idx); self.tabX = tabX; self.ic = ic; self.ds = ds
        self.need_seq = need_seq
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        k = self.idx[i]
        a = np.zeros((N_LABELS, F_ANAT), dtype=np.float32)
        a[:, 0] = self.ic[k]; a[:, 1] = self.ds[k]; a[:, 2:] = BP_ONEHOT
        item = {'anat': torch.from_numpy(a), 'tab': torch.from_numpy(self.tabX[k]),
                'sw': torch.tensor(sample_weights[k], dtype=torch.float32),
                'yn': torch.from_numpy(y_next[k].astype(np.float32)),
                'ys': torch.from_numpy(y_season[k].astype(np.float32))}
        if self.need_seq:
            pj = prev_idx[k]; valid = pj >= 0
            seq = self.tabX[np.where(valid, pj, 0)].copy(); seq[~valid] = 0.0
            item['seq'] = torch.from_numpy(seq.astype(np.float32))
            item['smask'] = torch.from_numpy(valid)
            item['hist'] = torch.from_numpy(np.concatenate([self.ic[k], self.ds[k]]).astype(np.float32))
        return item

def pw(y):
    return torch.tensor([(y[:, i].size - y[:, i].sum()) / max(y[:, i].sum(), 1)
                         for i in range(N_LABELS)], dtype=torch.float32).to(DEVICE)

def make_sched(optim, total_steps, warmup_frac):
    if warmup_frac <= 0: return None
    warm = max(1, int(total_steps * warmup_frac))
    def lr_lambda(step):
        if step < warm: return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

def train_neural_one(seed, inner, hold, vl, mode):
    '''Train on inner, select the epoch on hold, return val probabilities at the best-hold epoch.'''
    cfg = TRAIN_CFG['metic'] if mode == 'metic' else TRAIN_CFG['default']
    need_seq = (mode == 'metic')
    torch.manual_seed(seed)
    if USE_GPU: torch.cuda.manual_seed_all(seed)
    tab = StandardScaler().fit(tab_X[inner]).transform(tab_X).astype(np.float32)
    ic = StandardScaler().fit(inj_count_log[inner]).transform(inj_count_log).astype(np.float32)
    ds = StandardScaler().fit(days_log[inner]).transform(days_log).astype(np.float32)
    if mode == 'metic':   model = METICStyle(cfg['dropout'])
    elif mode == 'flat':  model = FlatMLP(TAB_DIM)
    else:                 model = TwoStream(TAB_DIM, mode)
    model = model.to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=WEIGHT_DECAY)
    ln = nn.BCEWithLogitsLoss(pos_weight=pw(y_next[inner]), reduction='none')
    ls = nn.BCEWithLogitsLoss(pos_weight=pw(y_season[inner]), reduction='none')
    mk = lambda idx, sh: DataLoader(AnatDS(idx, tab, ic, ds, need_seq),
                                    batch_size=BATCH_SIZE * (1 if sh else 2), shuffle=sh,
                                    num_workers=NUM_WORKERS, pin_memory=USE_GPU)
    trdl, hodl, vldl = mk(inner, True), mk(hold, False), mk(vl, False)
    sched = make_sched(optim, len(trdl) * cfg['epochs'], cfg['warmup'])
    def fwd(b):
        if need_seq:
            return model(b['tab'].to(DEVICE), b['seq'].to(DEVICE),
                         b['smask'].to(DEVICE), b['hist'].to(DEVICE))
        return model(b['anat'].to(DEVICE), b['tab'].to(DEVICE))
    def predict(dl):
        model.eval(); pn = []; ps = []
        with torch.no_grad():
            for b in dl:
                pr = torch.sigmoid(fwd(b))
                pr = torch.where(torch.isfinite(pr), pr, torch.tensor(0.5, device=pr.device))
                pn.append(pr[:, :, 0].cpu().numpy()); ps.append(pr[:, :, 1].cpu().numpy())
        return np.concatenate(pn), np.concatenate(ps)
    best = 0; best_vp = None; noimp = 0
    for ep in range(cfg['epochs']):
        model.train()
        for b in trdl:
            yn = b['yn'].to(DEVICE); ys_ = b['ys'].to(DEVICE); sw = b['sw'].to(DEVICE)
            optim.zero_grad(); lo = fwd(b)
            if not torch.isfinite(lo).all(): continue
            loss = ((ALPHA * ln(lo[:, :, 0], yn).mean(1)
                     + (1 - ALPHA) * ls(lo[:, :, 1], ys_).mean(1)) * sw).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optim.step()
            if sched is not None: sched.step()
        hn, hs = predict(hodl)
        sc = (macro_auc(y_next[hold], hn) + macro_auc(y_season[hold], hs)) / 2
        if sc > best: best = sc; noimp = 0; best_vp = predict(vldl)
        else:
            noimp += 1
            if noimp >= cfg['patience']: break
    del model; gc.collect()
    if USE_GPU: torch.cuda.empty_cache()
    return best_vp

def run_neural(mode, label):
    out = {}
    for split in VAL_SCHEDULE:
        inner, hold, vl = split_idx(split); vps = []
        for seed in SEEDS_NEURAL:
            vps.append(train_neural_one(seed, inner, hold, vl, mode))
        sc = score_seeds(vl, vps); report(label, split['name'], sc)
        out[split['name']] = sc
    return out
print('Neural models defined.')

# ============================================================================
# ---- notebook code cell 6 ----
# ============================================================================
# ============================== Tree and graph-tree models ==============================
def perbp_X(idx, bp, std_tab=None, nbr=None):
    src = tab_X if std_tab is None else std_tab
    cols = [src[idx], inj_count_log[idx][:, bp:bp+1], days_log[idx][:, bp:bp+1]]
    if nbr is not None: cols.append(nbr)
    return np.hstack(cols).astype(np.float32)

def cb_fit(X, y, sw, Xes=None, yes=None, seed=42):
    if y.sum() < MIN_TRAIN_POS or len(np.unique(y)) < 2: return None
    prm = dict(CB_PARAMS); prm['random_seed'] = seed
    prm['scale_pos_weight'] = (len(y) - y.sum()) / max(y.sum(), 1)
    clf = CatBoostClassifier(**prm)
    if Xes is not None and yes is not None and yes.sum() >= 1 and len(np.unique(yes)) >= 2:
        clf.fit(X, y, sample_weight=sw, eval_set=(Xes, yes), early_stopping_rounds=CB_EARLY_STOP)
    else:
        clf.fit(X, y, sample_weight=sw)
    return clf

def xgb_fit(X, y, sw, Xes, yes, seed=42):
    if y.sum() < MIN_TRAIN_POS or len(np.unique(y)) < 2: return None
    spw = (len(y) - y.sum()) / max(y.sum(), 1)
    if yes.sum() >= 1 and len(np.unique(yes)) >= 2:
        m = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed, scale_pos_weight=spw,
                              early_stopping_rounds=XGB_EARLY_STOP)
        m.fit(X, y, sample_weight=sw, eval_set=[(Xes, yes)], verbose=False)
    else:
        m = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed, scale_pos_weight=spw)
        m.fit(X, y, sample_weight=sw, verbose=False)
    return m

def lr_fit(X, y, sw):
    if y.sum() < MIN_TRAIN_POS or len(np.unique(y)) < 2: return None
    m = LogisticRegression(max_iter=LR_MAX_ITER, C=1.0, solver='lbfgs', class_weight='balanced')
    m.fit(X, y, sample_weight=sw); return m

def _perbp_once(kind, inner, hold, vl, seed):
    std_tab = None
    if kind == 'lr':
        std_tab = StandardScaler().fit(tab_X[inner]).transform(tab_X).astype(np.float32)
    pn = np.full((len(vl), N_LABELS), 0.5); ps = np.full((len(vl), N_LABELS), 0.5)
    for bp in range(N_LABELS):
        Xin = perbp_X(inner, bp, std_tab); Xho = perbp_X(hold, bp, std_tab); Xvl = perbp_X(vl, bp, std_tab)
        for yarr, pred in [(y_next, pn), (y_season, ps)]:
            if kind == 'lr':    m = lr_fit(Xin, yarr[inner, bp], sample_weights[inner])
            elif kind == 'xgb': m = xgb_fit(Xin, yarr[inner, bp], sample_weights[inner], Xho, yarr[hold, bp], seed)
            else:               m = cb_fit(Xin, yarr[inner, bp], sample_weights[inner], Xho, yarr[hold, bp], seed)
            if m is None: continue
            pred[:, bp] = m.predict_proba(Xvl)[:, 1]
    return pn, ps

def run_perbp(kind, label):
    '''Logistic regression is deterministic (lbfgs, no subsampling): fit once, replicate the
    result across the seed slots so the aggregation code is uniform. Trees are genuinely reseeded.'''
    seeds = [SEEDS_TREE[0]] if kind == 'lr' else SEEDS_TREE
    out = {}
    for split in VAL_SCHEDULE:
        inner, hold, vl = split_idx(split)
        vps = [_perbp_once(kind, inner, hold, vl, s) for s in seeds]
        if kind == 'lr': vps = vps * len(SEEDS_TREE)
        sc = score_seeds(vl, vps); report(label, split['name'], sc)
        out[split['name']] = sc; gc.collect()
    return out

# ---------------- CB-long (multi-task tree) ----------------
def long_X(idx):
    n = len(idx)
    return np.hstack([np.repeat(tab_X[idx], N_LABELS, axis=0),
                      inj_count_log[idx].reshape(-1, 1), days_log[idx].reshape(-1, 1),
                      np.tile(np.eye(N_LABELS, dtype=np.float32), (n, 1))]).astype(np.float32)

def run_cblong(label):
    out = {}
    for split in VAL_SCHEDULE:
        inner, hold, vl = split_idx(split)
        Xin = long_X(inner); Xho = long_X(hold); Xvl = long_X(vl)
        swin = np.repeat(sample_weights[inner], N_LABELS)
        vps = []
        for seed in SEEDS_TREE:
            pr = {}
            for key, yarr in [('y_next', y_next), ('y_season', y_season)]:
                clf = cb_fit(Xin, yarr[inner].reshape(-1), swin, Xho, yarr[hold].reshape(-1), seed)
                pr[key] = clf.predict_proba(Xvl)[:, 1].reshape(len(vl), N_LABELS)
            vps.append((pr['y_next'], pr['y_season']))
        sc = score_seeds(vl, vps); report(label, split['name'], sc)
        out[split['name']] = sc
        del Xin, Xho, Xvl; gc.collect()
    return out

# ---------------- EBBS-anat (label propagation over per-BP CatBoost) ----------------
def row_normalize(A):
    W = A.copy(); deg = W.sum(axis=1)
    for i in range(N_LABELS):
        if deg[i] > 0: W[i] = W[i] / deg[i]
        else: W[i, i] = 1.0
    return W
_A = np.zeros((N_LABELS, N_LABELS))
for a, b in _pairs: _A[a, b] = 1.0; _A[b, a] = 1.0
W_ANAT = row_normalize(_A)

def lp_smooth(P, W=W_ANAT, alpha=LP_ALPHA, iters=LP_ITERS):
    P0 = P.astype(np.float64); S = P0.copy()
    for _ in range(iters): S = (1 - alpha) * P0 + alpha * (S @ W.T)
    return S

def _ebbs_once(inner, hold, vl, seed):
    tr_full = np.concatenate([inner, hold])
    in_mask = np.isin(tr_full, inner); ho_mask = np.isin(tr_full, hold)
    res = {}
    for key, yarr in [('y_next', y_next), ('y_season', y_season)]:
        val_r0 = np.full((len(vl), N_LABELS), 0.5)
        for bp in range(N_LABELS):
            clf = cb_fit(perbp_X(inner, bp), yarr[inner, bp], sample_weights[inner],
                         perbp_X(hold, bp), yarr[hold, bp], seed)
            if clf is None: continue
            val_r0[:, bp] = clf.predict_proba(perbp_X(vl, bp))[:, 1]
        oof = np.full((len(tr_full), N_LABELS), 0.5)
        kf = KFold(n_splits=N_OOF_FOLDS, shuffle=True, random_state=seed)
        for tl, hl in kf.split(tr_full):
            a_tr = tr_full[tl]; a_ho = tr_full[hl]
            for bp in range(N_LABELS):
                clf = cb_fit(perbp_X(a_tr, bp), yarr[a_tr, bp], sample_weights[a_tr],
                             perbp_X(a_ho, bp), yarr[a_ho, bp], seed)
                if clf is None: continue
                oof[hl, bp] = clf.predict_proba(perbp_X(a_ho, bp))[:, 1]
        nbr_tr = lp_smooth(oof); nbr_vl = lp_smooth(val_r0)
        val_r1 = np.full((len(vl), N_LABELS), 0.5)
        for bp in range(N_LABELS):
            clf = cb_fit(perbp_X(tr_full[in_mask], bp, nbr=nbr_tr[in_mask]),
                         yarr[tr_full[in_mask], bp], sample_weights[tr_full[in_mask]],
                         perbp_X(tr_full[ho_mask], bp, nbr=nbr_tr[ho_mask]),
                         yarr[tr_full[ho_mask], bp], seed)
            if clf is None: continue
            val_r1[:, bp] = clf.predict_proba(perbp_X(vl, bp, nbr=nbr_vl))[:, 1]
        res[key] = val_r1
    return res['y_next'], res['y_season']

def run_ebbs(label):
    out = {}
    for split in VAL_SCHEDULE:
        inner, hold, vl = split_idx(split)
        vps = [_ebbs_once(inner, hold, vl, s) for s in SEEDS_TREE]
        sc = score_seeds(vl, vps); report(label, split['name'], sc)
        out[split['name']] = sc; gc.collect()
    return out
print('Tree / graph-tree models defined.')

# ============================================================================
# ---- notebook code cell 8 ----
# ============================================================================
# ============================== Three pre-registered candidates ==============================
class BPNetFiLM(nn.Module):
    '''BPNet-MLP, but body-part identity scales and shifts the broadcast tabular embedding.
    gamma=1, beta=0 at init => exactly BPNet-MLP at step 0.'''
    def __init__(self, tab_dim, embed_dim=EMBED):
        super().__init__()
        self.tab_mlp = nn.Sequential(nn.Linear(tab_dim, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                                     nn.Linear(128, embed_dim))
        self.node = nn.Sequential(nn.Linear(F_ANAT, embed_dim), nn.ReLU(), nn.Dropout(DROPOUT))
        self.gamma = nn.Parameter(torch.ones(N_LABELS, embed_dim))
        self.beta = nn.Parameter(torch.zeros(N_LABELS, embed_dim))
        self.head = nn.Sequential(nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(32, 2))
    def forward(self, anat, tab):
        a = self.node(anat)
        t = self.tab_mlp(tab).unsqueeze(1)                       # B,1,E
        t = t * self.gamma.unsqueeze(0) + self.beta.unsqueeze(0)  # B,18,E
        return self.head(torch.cat([a, t], dim=-1))

class BPNetLoRA(nn.Module):
    '''Shared per-body-part head plus a rank-r per-body-part correction.
    B=0 at init => exactly BPNet-MLP at step 0.'''
    def __init__(self, tab_dim, embed_dim=EMBED, rank=4):
        super().__init__()
        self.tab_mlp = nn.Sequential(nn.Linear(tab_dim, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                                     nn.Linear(128, embed_dim))
        self.node = nn.Sequential(nn.Linear(F_ANAT, embed_dim), nn.ReLU(), nn.Dropout(DROPOUT))
        self.head = nn.Sequential(nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(32, 2))
        self.drop = nn.Dropout(DROPOUT)
        self.A = nn.Parameter(torch.randn(N_LABELS, embed_dim * 2, rank) * 0.01)
        self.B = nn.Parameter(torch.zeros(N_LABELS, rank, 2))
    def forward(self, anat, tab):
        a = self.node(anat); t = self.tab_mlp(tab)
        tb = t.unsqueeze(1).expand(t.shape[0], N_LABELS, -1)
        fused = torch.cat([a, tb], dim=-1)                        # B,18,2E
        shared = self.head(fused)                                 # B,18,2
        z = torch.einsum('bne,ner->bnr', self.drop(fused), self.A)
        return shared + torch.einsum('bnr,nrk->bnk', z, self.B)

class AnatPLRStream(nn.Module):
    '''Anatomical stream with PLR embeddings on the TWO continuous injury-history features.
    The 18-dim body-part one-hot passes through unembedded (it is categorical already).'''
    def __init__(self, embed_dim=EMBED, n_freq=PLR_N_FREQ, sigma=PLR_SIGMA, d_out=PLR_D_OUT):
        super().__init__()
        self.plr = PLREmbedding(2, n_freq, sigma, d_out)      # log inj-count, log days-since
        self.lin = nn.Linear(2 * d_out + N_LABELS, embed_dim)
        self.drop = nn.Dropout(DROPOUT)
    def forward(self, anat):                                   # B,18,20
        B, Nn, _ = anat.shape
        emb = self.plr(anat[..., :2].reshape(B * Nn, 2)).reshape(B, Nn, -1)
        return self.drop(F.relu(self.lin(torch.cat([emb, anat[..., 2:]], dim=-1))))

class BPNetPLRAnat(nn.Module):
    '''tab_stream: plain MLP (as BPNet-MLP)  |  anat_stream: PLR-embedded.'''
    def __init__(self, tab_dim, embed_dim=EMBED, plr_tab=False):
        super().__init__()
        if plr_tab:
            self.tab_mlp = nn.Sequential(PLREmbedding(tab_dim),
                nn.Linear(tab_dim * PLR_D_OUT, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                nn.Linear(128, embed_dim))
        else:
            self.tab_mlp = nn.Sequential(nn.Linear(tab_dim, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                                         nn.Linear(128, embed_dim))
        self.node = AnatPLRStream(embed_dim)
        self.head = nn.Sequential(nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(32, 2))
    def forward(self, anat, tab):
        a = self.node(anat); t = self.tab_mlp(tab)
        tb = t.unsqueeze(1).expand(t.shape[0], N_LABELS, -1)
        return self.head(torch.cat([a, tb], dim=-1))

class BPNetDeepNode(nn.Module):
    '''BPNet-MLP with a second 64 -> 64 layer in the anatomical stream, so both streams are
    two layers deep instead of the current 2 (tabular) / 1 (anatomical) asymmetry.'''
    def __init__(self, tab_dim, embed_dim=EMBED):
        super().__init__()
        self.tab_mlp = nn.Sequential(nn.Linear(tab_dim, 128), nn.ReLU(), nn.Dropout(DROPOUT),
                                     nn.Linear(128, embed_dim))
        self.node = nn.Sequential(nn.Linear(F_ANAT, embed_dim), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(DROPOUT))
        self.head = nn.Sequential(nn.Linear(embed_dim * 2, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(32, 2))
    def forward(self, anat, tab):
        a = self.node(anat); t = self.tab_mlp(tab)
        tb = t.unsqueeze(1).expand(t.shape[0], N_LABELS, -1)
        return self.head(torch.cat([a, tb], dim=-1))

# register the new neural modes with the existing trainer
def build_model(mode):
    if mode == 'metic':     return METICStyle(TRAIN_CFG['metic']['dropout'])
    if mode == 'flat':      return FlatMLP(TAB_DIM)
    if mode == 'film':      return BPNetFiLM(TAB_DIM)
    if mode == 'lora':      return BPNetLoRA(TAB_DIM)
    if mode == 'plr_anat':  return BPNetPLRAnat(TAB_DIM, plr_tab=False)
    if mode == 'plr_both':  return BPNetPLRAnat(TAB_DIM, plr_tab=True)
    if mode == 'deepnode':  return BPNetDeepNode(TAB_DIM)
    return TwoStream(TAB_DIM, mode)

# monkey-patch the builder into the trainer defined above
import types
_src_train = train_neural_one
def train_neural_one(seed, inner, hold, vl, mode):
    cfg = TRAIN_CFG['metic'] if mode == 'metic' else TRAIN_CFG['default']
    need_seq = (mode == 'metic')
    torch.manual_seed(seed)
    if USE_GPU: torch.cuda.manual_seed_all(seed)
    tab = StandardScaler().fit(tab_X[inner]).transform(tab_X).astype(np.float32)
    ic = StandardScaler().fit(inj_count_log[inner]).transform(inj_count_log).astype(np.float32)
    ds = StandardScaler().fit(days_log[inner]).transform(days_log).astype(np.float32)
    model = build_model(mode).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=WEIGHT_DECAY)
    ln = nn.BCEWithLogitsLoss(pos_weight=pw(y_next[inner]), reduction='none')
    ls = nn.BCEWithLogitsLoss(pos_weight=pw(y_season[inner]), reduction='none')
    mk = lambda idx, sh: DataLoader(AnatDS(idx, tab, ic, ds, need_seq),
                                    batch_size=BATCH_SIZE * (1 if sh else 2), shuffle=sh,
                                    num_workers=NUM_WORKERS, pin_memory=USE_GPU)
    trdl, hodl, vldl = mk(inner, True), mk(hold, False), mk(vl, False)
    sched = make_sched(optim, len(trdl) * cfg['epochs'], cfg['warmup'])
    def fwd(b):
        if need_seq:
            return model(b['tab'].to(DEVICE), b['seq'].to(DEVICE),
                         b['smask'].to(DEVICE), b['hist'].to(DEVICE))
        return model(b['anat'].to(DEVICE), b['tab'].to(DEVICE))
    def predict(dl):
        model.eval(); pn = []; ps = []
        with torch.no_grad():
            for b in dl:
                pr = torch.sigmoid(fwd(b))
                pr = torch.where(torch.isfinite(pr), pr, torch.tensor(0.5, device=pr.device))
                pn.append(pr[:, :, 0].cpu().numpy()); ps.append(pr[:, :, 1].cpu().numpy())
        return np.concatenate(pn), np.concatenate(ps)
    best = 0; best_vp = None; noimp = 0
    for ep in range(cfg['epochs']):
        model.train()
        for b in trdl:
            yn = b['yn'].to(DEVICE); ys_ = b['ys'].to(DEVICE); sw = b['sw'].to(DEVICE)
            optim.zero_grad(); lo = fwd(b)
            if not torch.isfinite(lo).all(): continue
            loss = ((ALPHA * ln(lo[:, :, 0], yn).mean(1)
                     + (1 - ALPHA) * ls(lo[:, :, 1], ys_).mean(1)) * sw).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optim.step()
            if sched is not None: sched.step()
        hn, hs = predict(hodl)
        sc = (macro_auc(y_next[hold], hn) + macro_auc(y_season[hold], hs)) / 2
        if sc > best: best = sc; noimp = 0; best_vp = predict(vldl)
        else:
            noimp += 1
            if noimp >= cfg['patience']: break
    del model; gc.collect()
    if USE_GPU: torch.cuda.empty_cache()
    return best_vp

# parameter counts, for the paper
print('  parameter counts:')
for nm, md_ in [('BPNet-MLP', TwoStream(TAB_DIM, 'mlp')),
                ('BPNet-PLR', TwoStream(TAB_DIM, 'plr')),
                ('BPNet-FiLM', BPNetFiLM(TAB_DIM)),
                ('BPNet-LoRA', BPNetLoRA(TAB_DIM)),
                ('BPNet-PLR-anat', BPNetPLRAnat(TAB_DIM, plr_tab=False)),
                ('BPNet-PLR-both', BPNetPLRAnat(TAB_DIM, plr_tab=True)),
                ('BPNet-MLP-deepnode', BPNetDeepNode(TAB_DIM))]:
    print(f'    {nm:<20} {sum(q.numel() for q in md_.parameters()):>9,}')

# sanity: the 2x2 over where PLR embeddings are applied
print('\n  PLR placement grid:')
print('    BPNet-MLP           tabular: plain   anatomical: plain')
print('    BPNet-PLR           tabular: PLR     anatomical: plain')
print('    BPNet-PLR-anat      tabular: plain   anatomical: PLR')
print('    BPNet-PLR-both      tabular: PLR     anatomical: PLR')
print('\nCandidates defined.')

# ============================================================================
# ---- notebook code cell 10 ----
# ============================================================================
# ============================== Run every model ==============================
PART = os.path.join(OUTPUT_DIR, 'v70_partial.json')
PRED = os.path.join(OUTPUT_DIR, 'v70_finalsplit_preds.npz')

try:
    R
except NameError:
    R = {}
PRED_STORE = globals().get('PRED_STORE', {})     # ensemble val predictions on the final split

# ---- resume: reload anything a previous session already finished ----
if not R and os.path.exists(PART):
    R = json.load(open(PART))
    print(f'RESUMED {len(R)} models from {PART}: {list(R)}')
if not PRED_STORE and os.path.exists(PRED):
    z = np.load(PRED)
    for k in z.files:
        if k.endswith('__n'):
            m = k[:-3]
            PRED_STORE[m] = (z[m + '__n'], z[m + '__s'])
    print(f'RESUMED {len(PRED_STORE)} final-split prediction sets')

t0 = time.time()
def stamp(): return f'[{(time.time()-t0)/60:.1f}min]'

def checkpoint():
    slim = {m: {s: {k: v for k, v in d.items() if k != 'ens_pred'}
                for s, d in R[m].items()} for m in R}
    with open(PART, 'w') as f:
        json.dump(slim, f, indent=2, default=float)
    if PRED_STORE:
        flat = {}
        for m, (a, b) in PRED_STORE.items():
            flat[m + '__n'] = a; flat[m + '__s'] = b
        np.savez_compressed(PRED, **flat)

JOBS = [
    ('LogisticRegression', lambda: run_perbp('lr',  'LR')),
    ('XGBoost',            lambda: run_perbp('xgb', 'XGB')) if HAS_XGB else None,
    ('CatBoost-perBP',     lambda: run_perbp('cb',  'CB-perBP')),
    ('Flat-MLP',           lambda: run_neural('flat',   'Flat-MLP')),
    ('BPNet-Linear',       lambda: run_neural('linear', 'BPNet-Linear')),
    ('BPNet-MLP',          lambda: run_neural('mlp',    'BPNet-MLP')),
    ('BPNet-PLR',          lambda: run_neural('plr',    'BPNet-PLR')),
    ('BPNet-GAT',          lambda: run_neural('gat',    'BPNet-GAT')),
    ('CB-long',            lambda: run_cblong('CB-long')),
    ('METIC-style',        lambda: run_neural('metic',  'METIC-style')),
    # --- pre-registered candidates ---
    ('BPNet-PLR-anat',     lambda: run_neural('plr_anat', 'BPNet-PLR-anat')),
    ('BPNet-PLR-both',     lambda: run_neural('plr_both', 'BPNet-PLR-both')),
    ('BPNet-FiLM',         lambda: run_neural('film',     'BPNet-FiLM')),
    ('BPNet-LoRA',         lambda: run_neural('lora',     'BPNet-LoRA')),
    ('BPNet-MLP-deepnode', lambda: run_neural('deepnode', 'BPNet-MLP-deepnode')),
]
if RUN_EBBS: JOBS.append(('EBBS-anat', lambda: run_ebbs('EBBS-anat')))
JOBS = [j for j in JOBS if j is not None]

for name, fn in JOBS:
    if name in R:
        print(f'=== {name}: already done, skipping ==='); continue
    print(f'\n=== {name} === {stamp()}')
    res = fn()
    if res is None:
        print(f'  {name} skipped.'); continue
    R[name] = res
    PRED_STORE[name] = R[name][FINAL_SPLIT]['ens_pred']
    checkpoint()
print(f'\nAll models finished {stamp()}')

# ============================================================================
# ---- notebook code cell 11 ----
# ============================================================================
# ============================== Results ==============================
ORDER = ['LogisticRegression','XGBoost','CatBoost-perBP','METIC-style','Flat-MLP',
         'BPNet-Linear','BPNet-MLP','BPNet-PLR','BPNet-GAT','CB-long','EBBS-anat',
         'BPNet-PLR-anat','BPNet-PLR-both','BPNet-FiLM','BPNet-LoRA','BPNet-MLP-deepnode']
ORDER = [m for m in ORDER if m in R]
FAMILY = {'LogisticRegression':'linear, per-BP','XGBoost':'tree, per-BP','CatBoost-perBP':'tree, per-BP',
          'METIC-style':'transformer','Flat-MLP':'neural','BPNet-Linear':'linear, shared',
          'BPNet-MLP':'neural, shared','BPNet-PLR':'neural, shared','BPNet-GAT':'graph (msg-pass)',
          'CB-long':'tree, multi-task','EBBS-anat':'graph (label-prop)',
          'BPNet-PLR-anat':'neural, shared','BPNet-PLR-both':'neural, shared',
          'BPNet-FiLM':'neural, shared','BPNet-LoRA':'neural, shared',
          'BPNet-MLP-deepnode':'neural, shared'}
NEW_CANDIDATES = ['BPNet-PLR-anat','BPNet-PLR-both','BPNet-FiLM','BPNet-LoRA','BPNet-MLP-deepnode']

def roll(m, agg, key):
    v = np.array([R[m][s['name']][agg][key] for s in VAL_SCHEDULE])
    return v.mean(), v.std()

W = 108
print('=' * W)
print('TABLE 2 (v70) — one protocol, one seed policy, all models')
print('=' * W)
print(f'{"Model":<20}{"Family":<20}{"y_next":<20}{"y_pre":<20}{"P@1%":<8}')
print(f'{"":<40}{"mean-of-AUC":<20}{"mean-of-AUC":<20}')
print('-' * W)
for m in ORDER:
    nm, ns = roll(m, 'mean_auc', 'y_next')
    sm, ss = roll(m, 'mean_auc', 'y_season')
    pm, _  = roll(m, 'mean_auc', 'p_at_1pct_next')
    print(f'{m:<20}{FAMILY[m]:<20}{nm:.4f} +/- {ns:.3f}     {sm:.4f} +/- {ss:.3f}     {pm:.3f}')
print('-' * W)
print('mean +/- std across the 4 validation seasons; within a season, the mean of per-seed AUCs.')

print('\n' + '=' * W)
print('AGGREGATION COMPARISON — how much the v66 scheme adds')
print('=' * W)
print(f'{"Model":<20}{"mean-of-AUC":<24}{"AUC-of-mean-preds":<24}{"difference":<20}')
print('-' * W)
for m in ORDER:
    a_n, _ = roll(m, 'mean_auc', 'y_next'); a_s, _ = roll(m, 'mean_auc', 'y_season')
    e_n, _ = roll(m, 'ens_auc',  'y_next'); e_s, _ = roll(m, 'ens_auc',  'y_season')
    print(f'{m:<20}{a_n:.4f} / {a_s:.4f}          {e_n:.4f} / {e_s:.4f}          '
          f'{e_n-a_n:+.4f} / {e_s-a_s:+.4f}')
print('-' * W)
print('Positive difference = the ensemble reads higher than a single model, as expected.')
print('The paper describes mean-of-AUC; v66 reported AUC-of-mean-preds.')

print('\n' + '=' * W); print('SEED VARIANCE (within-split std across seeds, averaged over splits)'); print('=' * W)
for m in ORDER:
    sn = np.mean([R[m][s['name']]['seed_std']['y_next'] for s in VAL_SCHEDULE])
    ss_ = np.mean([R[m][s['name']]['seed_std']['y_season'] for s in VAL_SCHEDULE])
    print(f'  {m:<20} y_next {sn:.4f}   y_pre {ss_:.4f}')

print('\n' + '=' * W); print('STRUCTURE CONTRASTS (mean-of-AUC)'); print('=' * W)
def delta(a, b, label):
    if a not in R or b not in R: return
    dn = roll(a,'mean_auc','y_next')[0] - roll(b,'mean_auc','y_next')[0]
    ds = roll(a,'mean_auc','y_season')[0] - roll(b,'mean_auc','y_season')[0]
    wn = sum(1 for s in VAL_SCHEDULE
             if R[a][s['name']]['mean_auc']['y_next'] - R[b][s['name']]['mean_auc']['y_next'] >= WIN_THRESH)
    ws = sum(1 for s in VAL_SCHEDULE
             if R[a][s['name']]['mean_auc']['y_season'] - R[b][s['name']]['mean_auc']['y_season'] >= WIN_THRESH)
    print(f'  {label:<52} {dn:+.4f} / {ds:+.4f}   wins {wn}/4, {ws}/4')
delta('BPNet-Linear','LogisticRegression','SHARING at linear capacity')
delta('CB-long','CatBoost-perBP',         'SHARING for trees (multi-task)')
delta('BPNet-MLP','BPNet-Linear',         'NONLINEARITY, sharing fixed')
delta('BPNet-MLP','Flat-MLP',             'per-body-part parallel head')
delta('BPNet-PLR','BPNet-MLP',            'PLR numerical embeddings')
delta('BPNet-GAT','BPNet-MLP',            'GRAPH: neural message passing')
delta('EBBS-anat','CatBoost-perBP',       'GRAPH: label propagation')

print('\n' + '=' * W)
print('PRE-REGISTERED VERDICT on the three new candidates')
print('criterion: >= +0.005 macro AUC on >= 3 of 4 splits, vs BOTH incumbents')
print('=' * W)
for cand in [c for c in NEW_CANDIDATES if c in R]:
    print(f'  {cand}  ({FAMILY[cand]})')
    verdicts = []
    for inc in ['CB-long', 'BPNet-PLR']:
        if inc not in R: continue
        line = []
        for key, nice in [('y_next','y_next'), ('y_season','y_pre')]:
            wins = sum(1 for s in VAL_SCHEDULE
                       if R[cand][s['name']]['mean_auc'][key]
                          - R[inc][s['name']]['mean_auc'][key] >= WIN_THRESH)
            d = roll(cand,'mean_auc',key)[0] - roll(inc,'mean_auc',key)[0]
            line.append(f'{nice} {d:+.4f} ({wins}/4)')
            verdicts.append(wins >= 3)
        print(f'      vs {inc:<14} ' + '   '.join(line))
    print(f'      --> {"BEATS BOTH INCUMBENTS" if all(verdicts) and verdicts else "NOT CONFIRMED"}')
print('\n  Reminder: every candidate above was pre-registered in the cell above this run.')
print('  Report all three regardless of outcome.')

print('\n' + '=' * W); print(f'PAIRED BOOTSTRAP on {FINAL_SPLIT} ({N_BOOTSTRAP} resamples)'); print('=' * W)
_, _, vl_final = split_idx([s for s in VAL_SCHEDULE if s['name'] == FINAL_SPLIT][0])
def paired_boot(ma, mb, key):
    if ma not in PRED_STORE or mb not in PRED_STORE: return None
    yt = (y_next if key == 'y_next' else y_season)[vl_final]
    pa = PRED_STORE[ma][0 if key == 'y_next' else 1]
    pb = PRED_STORE[mb][0 if key == 'y_next' else 1]
    rng = np.random.default_rng(0); n = len(yt); d = []
    for _ in range(N_BOOTSTRAP):
        ix = rng.integers(0, n, n)
        try: d.append(macro_auc(yt[ix], pa[ix]) - macro_auc(yt[ix], pb[ix]))
        except Exception: pass
    d = np.array([x for x in d if np.isfinite(x)])
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
best_tree = max([m for m in ORDER if 'tree' in FAMILY[m]],
                key=lambda m: roll(m,'mean_auc','y_next')[0], default=None)
best_mlp = max([m for m in ORDER if 'neural' in FAMILY[m] or 'shared' in FAMILY[m]],
               key=lambda m: roll(m,'mean_auc','y_next')[0], default=None)
print(f'  best tree = {best_tree}   best MLP = {best_mlp}')
for key, nice in [('y_next','y_next'), ('y_season','y_pre')]:
    r = paired_boot(best_tree, best_mlp, key)
    if r: print(f'  {nice}: {r[0]:+.4f}  95% CI [{r[1]:+.4f}, {r[2]:+.4f}]  '
                f'{"includes 0" if r[1] <= 0 <= r[2] else "EXCLUDES 0"}')

# ---- persist ----
slim = {m: {s: {k: v for k, v in d.items() if k != 'ens_pred'} for s, d in R[m].items()} for m in R}
with open(os.path.join(OUTPUT_DIR, 'v70_table2.json'), 'w') as f:
    json.dump({'results': slim, 'order': ORDER, 'family': FAMILY,
               'seeds_neural': SEEDS_NEURAL, 'seeds_tree': SEEDS_TREE,
               'protocol': 'train on inner; select on last training season; evaluate on val; no refit',
               'aggregation': 'mean_auc = mean of per-seed macro AUC (paper protocol); '
                              'ens_auc = macro AUC of seed-averaged predictions (v66 protocol)'},
              f, indent=2, default=float)
print(f'\nSaved {OUTPUT_DIR}/v70_table2.json')

print('\n--- LaTeX rows (mean-of-AUC, paste into the Table 2 tabular) ---')
PM = chr(92) + 'pm'; EOL = chr(92) + chr(92)
for m in ORDER:
    nm, ns = roll(m,'mean_auc','y_next'); sm, ss = roll(m,'mean_auc','y_season')
    pm_, _ = roll(m,'mean_auc','p_at_1pct_next')
    print(f'{m} & {FAMILY[m]} & ${nm:.4f} {PM} {ns:.3f}$ & ${sm:.4f} {PM} {ss:.3f}$ & ${pm_:.3f}$ {EOL}')
