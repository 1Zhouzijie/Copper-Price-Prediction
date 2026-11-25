"""Matched historical rolling benchmarks for next-day half-width and center.

Run prepare, then classical/neural (independently), then summarize and audit.
For the single-channel trading baseline alone, run prepare then width-expert.
Only T is used to fit parameters/scalers; V selects hyperparameters/checkpoints.
Cfit/Cval from the old protocol remain unused. No evaluation labels tune models.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
import torch
from torch import nn
from torch.nn import functional as F
import xgboost
from xgboost import XGBRegressor
from .interval_cnn import IntervalCNN
from ..data import seed_all, copper_cnn_features, build_cnn_matrix_from_features, build_target

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'forecasting/protocol.json'
CFG = json.loads(CONFIG.read_text(encoding='utf-8'))['benchmark']
SOURCE = ROOT / CFG['source']
OUT = ROOT / CFG['output']
TARGETS = ['width', 'center']
MODELS = ['Ridge', 'SVR', 'RF', 'XGBoost', 'MLP', 'CNN']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()) + '\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load():
    with np.load(SOURCE / 'data.npz') as z:
        a = {k: z[k].copy() for k in z.files}
    protocol = read(SOURCE / 'protocol.json')
    folds = [{k: np.arange(*v) for k, v in fold['indices'].items()} for fold in protocol['folds']]
    return a, protocol, folds


def target(a, name):
    y = a['y'].astype(np.float64)
    return (y[:, 1] - y[:, 0]) / 2 if name == 'width' else y.mean(1)


def clamp(p, name):
    return np.maximum(p, CFG['width_floor']) if name == 'width' else p


def metrics(y, p):
    return dict(mae_pp=float(100 * np.mean(np.abs(y-p))),
                rmse_pp=float(100 * np.sqrt(np.mean((y-p)**2))),
                corr=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else float('nan'))


def verify_seal():
    for name, value in read(OUT / 'input_seal.json').items():
        assert digest(ROOT / name) == value, f'Changed input: {name}'


def prepare():
    if OUT.exists():
        raise RuntimeError('Output already exists; resume using classical/neural/summarize/audit')
    a, old, folds = load()
    seal = read(SOURCE / 'preflight_seal.json')
    for name in ['data.npz', 'protocol.json', 'raw_prefix.csv']:
        p = SOURCE / name
        assert digest(p) == seal[p.relative_to(ROOT).as_posix()]
    assert a['x'].shape == (2749, 10, 20)
    assert np.isfinite(a['x']).all() and np.isfinite(a['y']).all()
    assert np.all(a['x'][:, 9] == 0)
    assert np.all(a['y'][:, 1] >= a['y'][:, 0])
    assert len(set(a['dates'])) == 2749 and np.all(a['dates'][1:] > a['dates'][:-1])
    assert np.all(a['target_dates'] > a['dates'])
    e = np.concatenate([f['E'] for f in folds])
    assert len(e) == len(set(e)) == 1200
    for f in folds:
        assert a['target_dates'][f['T'][-1]] < a['dates'][f['V'][0]]
        assert a['target_dates'][f['V'][-1]] < a['dates'][f['E'][0]]
        assert not set(f['T']) & set(f['V']) and not set(f['V']) & set(f['E'])
    # Independently reconstruct the saved feature/label arrays from the sealed raw prefix.
    raw = pd.read_csv(SOURCE / 'raw_prefix.csv', parse_dates=['date']).set_index('date')
    feat = copper_cnn_features(raw)
    x = np.stack([build_cnn_matrix_from_features(feat, pd.Timestamp(str(d))) for d in a['dates']])
    y = np.stack([build_target(raw, pd.Timestamp(str(d))) for d in a['dates']])
    np.testing.assert_array_equal(x, a['x'])
    np.testing.assert_array_equal(y, a['y'])
    OUT.mkdir(parents=True)
    dump(OUT / 'protocol.json', dict(**CFG, folds=old['folds'], model_config=old['model_config'],
        normalization='Tabular and MLP: each lag-column, T only; CNN: each channel over T and time, T only',
        tuning='RF/XGBoost/MLP grid on seed42; chosen architecture/hyperparameters fixed across five seeds; each neural seed selects its own V-MSE epoch',
        fitting='T only, frozen through unused Cfit/Cval and E; expanding T at next 200-origin fold',
        output_aggregation='Mean of per-seed concatenated-E metrics, never five times the market sample count',
        runtime=dict(python=sys.version, sklearn=sklearn.__version__, numpy=np.__version__,
                     pandas=pd.__version__, xgboost=xgboost.__version__, torch=torch.__version__,
                     device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')))
    paths = [CONFIG, Path(__file__), ROOT/'forecasting/baselines/interval_cnn.py',
             ROOT/'forecasting/data.py',
             SOURCE/'data.npz', SOURCE/'protocol.json', SOURCE/'raw_prefix.csv', OUT/'protocol.json']
    dump(OUT/'input_seal.json', {p.relative_to(ROOT).as_posix(): digest(p) for p in paths})
    dump(OUT/'preflight.json', dict(samples=2749, evaluation_dates=1200,
        evaluation_start=a['dates'][e[0]], evaluation_end=a['dates'][e[-1]],
        raw_reconstruction_exact=True, chronological_label_boundaries=True, eoi_disabled=True))
    print('PREPARED 2749 origins; 1200 unique E dates; exact raw reconstruction passed', flush=True)


def standardized(a, f, name):
    x = a['x'][:, CFG[name+'_channels'], :].astype(np.float64).reshape(len(a['x']), -1)
    mu = x[f['T']].mean(0)
    sd = np.maximum(x[f['T']].std(0), 1e-6)
    return (x-mu)/sd, mu, sd


def pred_frame(a, f, fold, name, model, seed, pred):
    frames = []
    for stage in ['V', 'E']:
        ix = f[stage]
        frames.append(pd.DataFrame(dict(fold=fold, target=name, model=model, seed=seed,
            stage=stage, index=ix, date=a['dates'][ix], target_date=a['target_dates'][ix],
            actual=target(a, name)[ix], predicted=pred[ix])))
    return pd.concat(frames, ignore_index=True)


def grids(model, p):
    if model == 'Ridge':
        return [dict(alpha=v) for v in CFG['ridge_alphas']]
    if model == 'SVR':
        return [dict(C=c, epsilon=e, gamma=g/p) for c,e,g in itertools.product(
            CFG['svr_c'], CFG['svr_epsilon'], CFG['svr_gamma_multipliers'])]
    if model == 'RF':
        return [dict(n_estimators=CFG['rf_n_estimators'], min_samples_leaf=l, max_features=m)
            for l,m in itertools.product(CFG['rf_min_samples_leaf'], CFG['rf_max_features'])]
    return [dict(n_estimators=n, max_depth=d, learning_rate=lr,
        min_child_weight=CFG['xgb_min_child_weight'], reg_lambda=CFG['xgb_reg_lambda'],
        subsample=CFG['xgb_subsample'], colsample_bytree=CFG['xgb_colsample_bytree'])
        for n,d,lr in itertools.product(CFG['xgb_n_estimators'], CFG['xgb_max_depth'], CFG['xgb_learning_rate'])]


def estimator(model, params, seed):
    if model == 'Ridge': return Ridge(**params, solver='cholesky')
    if model == 'SVR': return SVR(**params, kernel='rbf', cache_size=512)
    if model == 'RF': return RandomForestRegressor(**params, random_state=seed, n_jobs=4)
    return XGBRegressor(**params, random_state=seed, n_jobs=4,
                        objective='reg:squarederror', tree_method='hist')


def classical():
    verify_seal()
    a, _, folds = load()
    for fold, f in enumerate(folds, 1):
        for name in TARGETS:
            z, mu, sd = standardized(a, f, name)
            y = target(a, name)
            ym, ys = float(y[f['T']].mean()), float(y[f['T']].std())
            yt = (y-ym)/ys
            for model in MODELS[:4]:
                d = OUT / f'fold{fold:02d}' / name / model
                d.mkdir(parents=True, exist_ok=True)
                if (d/'complete.json').exists(): continue
                started = time.time()
                best_score = float('inf'); records = []
                for cid, params in enumerate(grids(model, z.shape[1])):
                    reg = estimator(model, params, CFG['tuning_seed']).fit(z[f['T']], yt[f['T']])
                    pv = clamp(reg.predict(z[f['V']])*ys+ym, name)
                    score = float(np.mean((pv-y[f['V']])**2))
                    records.append(dict(candidate=cid, val_mse=score, **params))
                    if score < best_score:
                        best_score, best_params, best_reg, best_id = score, params, reg, cid
                pd.DataFrame(records).to_csv(d/'validation_grid.csv', index=False)
                frames = []
                seeds = CFG['seeds'] if model in ['RF','XGBoost'] else [-1]
                for seed in seeds:
                    reg = best_reg if seed in [-1, CFG['tuning_seed']] else estimator(model,best_params,seed).fit(z[f['T']],yt[f['T']])
                    pred = clamp(reg.predict(z)*ys+ym, name)
                    assert np.isfinite(pred).all()
                    frames.append(pred_frame(a,f,fold,name,model,seed,pred))
                    joblib.dump(dict(model=reg, mean=mu, std=sd, ymean=ym, ystd=ys,
                                     channels=CFG[name+'_channels']), d/f'seed{seed}.joblib')
                pd.concat(frames).to_csv(d/'predictions.csv', index=False)
                dump(d/'complete.json', dict(best_params=best_params, best_candidate=best_id,
                    validation_mse=best_score, seconds=time.time()-started))
                print(f'CLASSICAL fold={fold} target={name} model={model} seconds={time.time()-started:.1f}', flush=True)


class ScalarMLP(nn.Module):
    def __init__(self, p, hidden, name):
        super().__init__()
        self.name = name
        layers = []
        for n in hidden:
            layers += [nn.Linear(p,n), nn.ReLU(), nn.Dropout(CFG['mlp_dropout'])]
            p = n
        layers.append(nn.Linear(p,1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        raw = self.layers(x).squeeze(-1)
        return F.softplus(raw)+100*CFG['width_floor'] if self.name=='width' else raw


def fit_mlp(z, y, f, name, hidden, wd, seed, device):
    seed_all(seed)
    net = ScalarMLP(z.shape[1],hidden,name).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=wd)
    xt = torch.tensor(z[f['T']],dtype=torch.float32,device=device)
    yt = torch.tensor(100*y[f['T']],dtype=torch.float32,device=device)
    xv = torch.tensor(z[f['V']],dtype=torch.float32,device=device)
    rng = np.random.default_rng(seed)
    best = float('inf'); history=[]
    for epoch in range(1,CFG['epochs']+1):
        net.train()
        for ix in np.array_split(rng.permutation(len(xt)),int(np.ceil(len(xt)/CFG['batch_size']))):
            loss=F.mse_loss(net(xt[ix]),yt[ix])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        net.eval()
        with torch.no_grad(): pv=net(xv).cpu().numpy()/100
        score=float(np.mean((pv-y[f['V']])**2))
        history.append(dict(epoch=epoch,val_mse=score))
        if score<best:
            best=score;state=copy.deepcopy(net.state_dict());best_epoch=epoch
    net.load_state_dict(state)
    with torch.no_grad():
        pred=np.concatenate([net(torch.tensor(z[i:i+256],dtype=torch.float32,device=device)).cpu().numpy()/100 for i in range(0,len(z),256)])
    return pred, dict(model={k:v.cpu() for k,v in state.items()},hidden=hidden,weight_decay=wd,
                      seed=seed,epoch=best_epoch,validation_mse=best), history


def neural_mlp(a, folds, device):
    for fold,f in enumerate(folds,1):
        for name in TARGETS:
            d=OUT/f'fold{fold:02d}'/name/'MLP';d.mkdir(parents=True,exist_ok=True)
            if (d/'complete.json').exists():continue
            started=time.time();z,mu,sd=standardized(a,f,name);y=target(a,name)
            best=float('inf');grid=[];histories=[]
            for cid,(hidden,wd) in enumerate(itertools.product(CFG['mlp_hidden'],CFG['mlp_weight_decay'])):
                pred,state,hist=fit_mlp(z,y,f,name,hidden,wd,CFG['tuning_seed'],device)
                grid.append(dict(candidate=cid,hidden=str(hidden),weight_decay=wd,val_mse=state['validation_mse'],epoch=state['epoch']))
                histories.extend([dict(candidate=cid,seed=CFG['tuning_seed'],**row) for row in hist])
                if state['validation_mse']<best:
                    best=state['validation_mse'];chosen=state;chosen_pred=pred;best_id=cid
            pd.DataFrame(grid).to_csv(d/'validation_grid.csv',index=False)
            frames=[]
            for seed in CFG['seeds']:
                if seed==CFG['tuning_seed']:pred,state=chosen_pred,chosen
                else:
                    pred,state,hist=fit_mlp(z,y,f,name,chosen['hidden'],chosen['weight_decay'],seed,device)
                    histories.extend([dict(candidate=best_id,seed=seed,**row) for row in hist])
                state=dict(**state,mean=mu,std=sd,target=name,channels=CFG[name+'_channels'])
                torch.save(state,d/f'seed{seed}.pt')
                frames.append(pred_frame(a,f,fold,name,'MLP',seed,pred))
            pd.DataFrame(histories).to_csv(d/'history.csv',index=False)
            pd.concat(frames).to_csv(d/'predictions.csv',index=False)
            dump(d/'complete.json',dict(best_candidate=best_id,hidden=chosen['hidden'],weight_decay=chosen['weight_decay'],seconds=time.time()-started))
            print(f'MLP fold={fold} target={name} seconds={time.time()-started:.1f}',flush=True)


def neural_cnn(a, old, folds, device):
    for fold,f in enumerate(folds,1):
        mu=a['x'][f['T']].mean((0,2),dtype=np.float64)
        sd=np.maximum(a['x'][f['T']].std((0,2),dtype=np.float64),1e-6)
        z=((a['x']-mu[None,:,None])/sd[None,:,None]).astype(np.float32)
        for seed in CFG['seeds']:
            d=OUT/f'fold{fold:02d}'/'CNN_joint'/f'seed{seed}';d.mkdir(parents=True,exist_ok=True)
            if (d/'complete.json').exists():continue
            started=time.time();seed_all(seed)
            net=IntervalCNN(old['model_config']).to(device)
            opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=CFG['cnn_weight_decay'])
            xt=torch.tensor(z[f['T']],device=device);yt=torch.tensor(a['y'][f['T']],device=device)
            xv=torch.tensor(z[f['V']],device=device)
            rng=np.random.default_rng(seed);best={name:float('inf') for name in TARGETS};states={};hist=[]
            for epoch in range(1,CFG['epochs']+1):
                net.train()
                for ix in np.array_split(rng.permutation(len(xt)),int(np.ceil(len(xt)/CFG['batch_size']))):
                    _,aux=net(xt[ix],return_aux=True)
                    loss=F.mse_loss(aux['global_center'],yt[ix].mean(1))+F.mse_loss(aux['global_half_range'],(yt[ix,1]-yt[ix,0])/2)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                net.eval()
                with torch.no_grad():bounds=net(xv).cpu().numpy()
                # Mean of squared residuals, not square of the mean residual.
                scores={name:float(np.mean(((bounds[:,1]-bounds[:,0])/2-target(a,name)[f['V']])**2)) if name=='width' else float(np.mean((bounds.mean(1)-target(a,name)[f['V']])**2)) for name in TARGETS}
                hist.append(dict(epoch=epoch,**{name+'_mse':s for name,s in scores.items()}))
                for name,score in scores.items():
                    if score<best[name]:
                        best[name]=score;states[name]=dict(model=copy.deepcopy(net.state_dict()),epoch=epoch,validation_mse=score)
            frames=[]
            for name,state in states.items():
                net.load_state_dict(state['model'])
                with torch.no_grad():
                    bounds=np.concatenate([net(torch.tensor(z[i:i+256],device=device)).cpu().numpy() for i in range(0,len(z),256)])
                pred=(bounds[:,1]-bounds[:,0])/2 if name=='width' else bounds.mean(1)
                frames.append(pred_frame(a,f,fold,name,'CNN',seed,pred))
                torch.save(dict(**state,mean=mu,std=sd,config=old['model_config'],seed=seed,target=name),d/f'{name}.pt')
            pd.concat(frames).to_csv(d/'predictions.csv',index=False)
            pd.DataFrame(hist).to_csv(d/'history.csv',index=False)
            dump(d/'complete.json',dict(seconds=time.time()-started,selected_epochs={n:s['epoch'] for n,s in states.items()}))
            print(f'CNN fold={fold} seed={seed} seconds={time.time()-started:.1f}',flush=True)


def neural():
    verify_seal();a,old,folds=load()
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    neural_cnn(a,old,folds,device)
    neural_mlp(a,folds,device)


def width_expert_forecasts(a, folds, device):
    """Average the five validation-selected CNN half-ranges for each trading date."""
    forecasts = []
    for fold, split in enumerate(folds, 1):
        indices = np.concatenate([split['Cval'], split['E']])
        stages = np.repeat(['Cval', 'E'], [len(split['Cval']), len(split['E'])])
        widths = []
        for seed in CFG['seeds']:
            path = OUT / f'fold{fold:02d}' / 'CNN_joint' / f'seed{seed}' / 'width.pt'
            # The project's own checkpoint includes the fitted NumPy scaler.
            state = torch.load(path, map_location='cpu', weights_only=False)
            net = IntervalCNN(state['config']).to(device)
            net.load_state_dict(state['model'])
            net.eval()
            x = (a['x'][indices] - state['mean'][None, :, None]) / state['std'][None, :, None]
            with torch.inference_mode():
                batches = torch.as_tensor(x, dtype=torch.float32).split(256)
                bounds = torch.cat([net(batch.to(device)).cpu() for batch in batches]).numpy()
            widths.append((bounds[:, 1] - bounds[:, 0]) / 2)
        predicted = np.mean(widths, axis=0)
        if not np.isfinite(predicted).all() or (predicted <= 0).any():
            raise ValueError(f'Invalid half-range in fold {fold}')
        forecasts.append(pd.DataFrame(dict(fold=fold, stage=stages, date=a['dates'][indices],
                                            target_date=a['target_dates'][indices], predicted=predicted)))
    return pd.concat(forecasts, ignore_index=True)


def width_expert():
    verify_seal()
    a, protocol, folds = load()
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Use the original joint training loss, seed sequence and validation selection.
    # Completed CNN fits can also be reused by the full neural benchmark.
    neural_cnn(a, protocol, folds, device)
    forecasts = width_expert_forecasts(a, folds, device)
    output = OUT / 's3_width_expert.csv'
    forecasts.to_csv(output, index=False)
    print(f'Saved {len(forecasts)} calibration and evaluation forecasts to {output}', flush=True)


def summarize():
    verify_seal();a,old,folds=load()
    paths=list(OUT.glob('fold*/width/*/predictions.csv'))+list(OUT.glob('fold*/center/*/predictions.csv'))+list(OUT.glob('fold*/CNN_joint/seed*/predictions.csv'))
    assert len(paths)==90, len(paths)
    p=pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)
    frames=[p]
    for fold,f in enumerate(folds,1):
        for name in TARGETS:
            baselines={'train_mean':np.full(len(a['x']),target(a,name)[f['T']].mean())}
            if name=='width':baselines.update(lag1=a['x'][:,5,-1]/2,rolling20=a['x'][:,5].mean(1)/2)
            else:baselines.update(zero=np.zeros(len(a['x'])))
            for model,pred in baselines.items():frames.append(pred_frame(a,f,fold,name,model,-1,pred))
    p=pd.concat(frames,ignore_index=True)
    p.to_csv(OUT/'predictions.csv',index=False)
    e=p[p.stage=='E']
    assert not p.duplicated(['target','model','seed','index','stage']).any()
    rows=[];frows=[]
    for keys,g in e.groupby(['target','model','seed']):
        assert len(g)==1200
        rows.append(dict(zip(['target','model','seed'],keys),**metrics(g.actual.to_numpy(),g.predicted.to_numpy())))
    for keys,g in e.groupby(['target','model','seed','fold']):
        frows.append(dict(zip(['target','model','seed','fold'],keys),**metrics(g.actual.to_numpy(),g.predicted.to_numpy())))
    perseed=pd.DataFrame(rows);perseed.to_csv(OUT/'seed_metrics.csv',index=False)
    pd.DataFrame(frows).to_csv(OUT/'fold_seed_metrics.csv',index=False)
    summary=perseed.groupby(['target','model']).agg(mae_pp=('mae_pp','mean'),mae_seed_sd=('mae_pp','std'),rmse_pp=('rmse_pp','mean'),corr=('corr','mean'),corr_seed_sd=('corr','std'),seeds=('seed','count')).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(frows).groupby(['target','model','fold'])[['mae_pp','corr']].mean().reset_index().to_csv(OUT/'fold_metrics.csv',index=False)
    # Paired moving-block intervals for mean daily absolute-loss differences.
    # Seeds are averaged within each date; market dates are the sampling units.
    diffs=[]
    for name in TARGETS:
        sub=e[e.target==name].copy();sub['ae_pp']=100*abs(sub.actual-sub.predicted)
        loss=sub.groupby(['model','index']).ae_pp.mean().unstack('model').sort_index()
        baseline='Ridge' if name=='width' else 'zero'
        for model in MODELS:
            if model==baseline:continue
            delta=(loss[model]-loss[baseline]).to_numpy()
            for block in CFG['bootstrap_blocks']:
                rng=np.random.default_rng(CFG['bootstrap_seed']);sim=[]
                for _ in range(CFG['bootstrap_repetitions']):
                    starts=rng.integers(0,len(delta)-block+1,size=int(np.ceil(len(delta)/block)))
                    ix=(starts[:,None]+np.arange(block)).ravel()[:len(delta)]
                    sim.append(float(delta[ix].mean()))
                lo,hi=np.quantile(sim,[.025,.975])
                diffs.append(dict(target=name,model=model,baseline=baseline,block=block,mae_diff_pp=delta.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(diffs).to_csv(OUT/'paired_mae_intervals.csv',index=False)
    print(summary.to_string(index=False),flush=True)


def audit():
    verify_seal();a,old,folds=load();p=pd.read_csv(OUT/'predictions.csv');e=p[p.stage=='E']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    assert np.isfinite(p[['actual','predicted']]).all().all()
    assert (p.loc[p.target=='width','predicted']>=CFG['width_floor']-1e-9).all()
    expected=set(np.concatenate([f['E'] for f in folds]))
    for (name,model,seed),g in e.groupby(['target','model','seed']):
        assert set(g['index'])==expected and len(g)==1200
        np.testing.assert_allclose(g.actual,target(a,name)[g['index']],atol=1e-15,rtol=0)
        assert np.array_equal(g.date.to_numpy(),a['dates'][g['index']])
    # Reload every fitted model/checkpoint and replay five evaluation dates per fold.
    replays=0
    for fold,f in enumerate(folds,1):
        ix=f['E'][[0,1,50,100,199]]
        for name in TARGETS:
            for model in MODELS:
                seeds=CFG['seeds'] if model in ['RF','XGBoost','MLP','CNN'] else [-1]
                for seed in seeds:
                    d=OUT/f'fold{fold:02d}'/name/model
                    if model in MODELS[:4]:
                        s=joblib.load(d/f'seed{seed}.joblib')
                        x=a['x'][ix][:,s['channels']].astype(float).reshape(len(ix),-1)
                        pred=clamp(s['model'].predict((x-s['mean'])/s['std'])*s['ystd']+s['ymean'],name)
                    elif model=='MLP':
                        s=torch.load(d/f'seed{seed}.pt',map_location='cpu',weights_only=False)
                        x=a['x'][:,s['channels']].astype(float).reshape(len(a['x']),-1)
                        net=ScalarMLP(x.shape[1],s['hidden'],name).to(device);net.load_state_dict(s['model']);net.eval()
                        z=(x-s['mean'])/s['std']
                        with torch.no_grad():
                            all_pred=np.concatenate([net(torch.tensor(z[j:j+256],device=device,dtype=torch.float32)).cpu().numpy()/100 for j in range(0,len(z),256)])
                        pred=all_pred[ix]
                    else:
                        s=torch.load(OUT/f'fold{fold:02d}'/'CNN_joint'/f'seed{seed}'/f'{name}.pt',map_location='cpu',weights_only=False)
                        net=IntervalCNN(s['config']).to(device);net.load_state_dict(s['model']);net.eval()
                        z=(a['x']-s['mean'][None,:,None])/s['std'][None,:,None]
                        with torch.no_grad():
                            all_bounds=np.concatenate([net(torch.tensor(z[j:j+256],device=device,dtype=torch.float32)).cpu().numpy() for j in range(0,len(z),256)])
                        b=all_bounds[ix]
                        pred=(b[:,1]-b[:,0])/2 if name=='width' else b.mean(1)
                    saved=e[(e.fold==fold)&(e.target==name)&(e.model==model)&(e.seed==seed)].set_index('index').loc[ix,'predicted'].to_numpy()
                    np.testing.assert_allclose(pred,saved,atol=2e-7,rtol=1e-5)
                    replays+=1
    # Independent metric formula using pandas reductions and centered products.
    sm=pd.read_csv(OUT/'summary.csv');rows=[]
    for (name,model),g in e.groupby(['target','model']):
        values=[]
        for seed,s in g.groupby('seed'):
            ac=s.actual-s.actual.mean();pc=s.predicted-s.predicted.mean()
            den=np.sqrt((ac*ac).sum()*(pc*pc).sum())
            corr=(ac*pc).sum()/den if s.predicted.std()>1e-12 else np.nan
            values.append([100*(s.actual-s.predicted).abs().sum()/len(s),corr])
        row=sm[(sm.target==name)&(sm.model==model)].iloc[0]
        calc=np.nanmean(values,axis=0) if model!='zero' else np.array(values[0])
        np.testing.assert_allclose(calc,[row.mae_pp,row['corr']],atol=1e-12,equal_nan=True)
        rows.append(dict(target=name,model=model,unique_evaluation_dates=g.date.nunique()))
    # Verify tuning winner is the smallest validation MSE, independently of E scores.
    for path in OUT.glob('fold*/*/*/validation_grid.csv'):
        grid=pd.read_csv(path);s=read(path.parent/'complete.json')
        assert int(grid.loc[grid.val_mse.idxmin(),'candidate'])==s['best_candidate']
    dump(OUT/'audit.json',dict(status='passed',reloaded_models=replays,replay_dates_per_model=5,
        independent_metrics=True,all_target_date_rows_verified=True,validation_grid_winners_verified=True,
        coverage=rows))
    dump(OUT/'result_seal.json',{path.relative_to(OUT).as_posix():digest(path) for path in OUT.rglob('*') if path.is_file() and path.name!='result_seal.json'})
    print(f'AUDIT PASSED: {replays} model reloads; all dates/labels/metrics checked',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','classical','neural','width-expert','summarize','audit'])
    args=parser.parse_args()
    globals()[args.phase.replace('-', '_')]()
