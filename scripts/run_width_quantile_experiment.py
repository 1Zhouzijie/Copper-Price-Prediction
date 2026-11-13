"""Prepare, train, score and audit the frozen next-day width experiment."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import QuantileRegressor
from copper_prediction.features import copper_cnn_features, build_cnn_matrix_from_features, build_target
from copper_prediction.model import CopperIntervalPredictor, CopperIntervalPredictorConfig
from copper_prediction.width_quantiles import (TAUS, seed_all, pinball, constant_multipliers,
    make_folds, fit_quantiles, OrderedQuantiles)

OUT = ROOT/'outputs/experiments/width_quantile_20261018'
CONFIG = ROOT/'configs/width_quantile_20261018.json'
OLD = ROOT/'outputs/models/cnn_only_range_width_specialist_expanded_fixed_holdout_eoi_disabled_seed42/training_config.json'
CODE = ['scripts/run_width_quantile_experiment.py', 'src/copper_prediction/width_quantiles.py',
        'src/copper_prediction/model.py', 'src/copper_prediction/features.py',
        'configs/width_quantile_20261018.json', 'reports/WIDTH_QUANTILE_PROTOCOL_20261018.md']
BASE_RULES = ['endpoint_mae', 'width_mse', 'width_mae', 'last']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda a:a.tolist())+'\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def arrays():
    with np.load(OUT/'data.npz') as f:
        return {k:f[k].copy() for k in f.files}


def config_and_folds():
    cfg = read(OUT/'protocol.json')
    folds = [{k:np.arange(*v) for k,v in f['indices'].items()} for f in cfg['folds']]
    return cfg, folds


def verify():
    for name, digest in read(OUT/'preflight_seal.json').items():
        assert sha(ROOT/name) == digest, f'Changed sealed input: {name}'


def prepare():
    if OUT.exists():
        raise RuntimeError('Output exists; use verify rather than overwrite')
    cfg = read(CONFIG)
    raw = ROOT/'data/raw/LME Copper.csv'
    dates = pd.to_datetime(pd.read_csv(raw, usecols=['date']).date)
    assert dates.is_monotonic_increasing and not dates.duplicated().any()
    count = int((dates <= cfg['raw_cutoff']).sum())
    frame = pd.read_csv(raw, nrows=count, parse_dates=['date']).set_index('date')
    assert frame.index.max() <= pd.Timestamp(cfg['raw_cutoff'])
    feat = copper_cnn_features(frame, eoi_publication_lag=1, eoi_feature_enabled=False)
    origins = frame.index[(frame.index >= cfg['origin_start']) & (frame.index <= cfg['origin_end'])]
    x = np.stack([build_cnn_matrix_from_features(feat,d) for d in origins])
    y = np.stack([build_target(frame,d) for d in origins])
    target_dates = [frame.index[frame.index.get_loc(d)+1] for d in origins]
    assert len(origins) == cfg['expected_samples']
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(x[:,9,:] == 0)
    assert np.all(y[:,1] >= y[:,0])
    folds = make_folds(len(origins),cfg['fold_count'],cfg['evaluation_size'],cfg['base_validation_size'],
                      cfg['calibration_fit_size'],cfg['calibration_validation_size'],cfg['boundary_gap'])
    cfg['folds'] = []
    date_rows = []
    for i,f in enumerate(folds,1):
        record = dict(fold=i,indices={},dates={})
        previous = None
        for name,idx in f.items():
            record['indices'][name] = [int(idx[0]),int(idx[-1]+1)]
            record['dates'][name] = dict(n=len(idx),start=str(origins[idx[0]].date()),end=str(origins[idx[-1]].date()),target_end=str(target_dates[idx[-1]].date()))
            if previous is not None:
                assert target_dates[previous[-1]] < origins[idx[0]]
            previous = idx
            date_rows += [dict(fold=i,stage=name,index=int(j),origin=str(origins[j].date()),target_date=str(target_dates[j].date())) for j in idx]
        cfg['folds'].append(record)
    cfg['model_config'] = read(OLD)['model_config']
    cfg['created_utc'] = datetime.now(timezone.utc).isoformat()
    cfg['runtime'] = dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
                          device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    cfg['raw_prefix_rows'] = count
    OUT.mkdir(parents=True)
    frame.to_csv(OUT/'raw_prefix.csv')
    np.savez_compressed(OUT/'data.npz',x=x,y=y,dates=origins.strftime('%Y-%m-%d').to_numpy(dtype='U10'),
                        target_dates=np.array([str(d.date()) for d in target_dates]))
    pd.DataFrame(date_rows).to_csv(OUT/'dates.csv',index=False)
    dump(OUT/'protocol.json',cfg)
    paths = [ROOT/p for p in CODE]+[OLD,OUT/'data.npz',OUT/'raw_prefix.csv',OUT/'dates.csv',OUT/'protocol.json']
    dump(OUT/'preflight_seal.json',{p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    print(json.dumps(dict(samples=len(origins),folds=[f['dates'] for f in cfg['folds']]),ensure_ascii=False),flush=True)


def predict_base(net,x,device):
    net.eval()
    predictions=[]
    with torch.no_grad():
        for i in range(0,len(x),256):
            predictions.append(net(torch.tensor(x[i:i+256],device=device,dtype=torch.float32)).cpu().numpy())
    return np.concatenate(predictions)


def fit_base(a,f,cfg,seed,directory,device):
    seed_all(seed)
    x,y=a['x'],a['y']
    mu=x[f['T']].mean((0,2),dtype=np.float64)
    sd=np.maximum(x[f['T']].std((0,2),dtype=np.float64),1e-6)
    normalized=((x-mu[None,:,None])/sd[None,:,None]).astype(np.float32)
    net=CopperIntervalPredictor(CopperIntervalPredictorConfig(**cfg['model_config'])).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    xt=torch.tensor(normalized[f['T']],device=device)
    yt=torch.tensor(y[f['T']],device=device)
    xv=torch.tensor(normalized[f['V']],device=device)
    yv=y[f['V']]
    rng=np.random.default_rng(seed)
    best={k:float('inf') for k in BASE_RULES[:-1]}
    records=[]
    for epoch in range(1,cfg['epochs']+1):
        net.train()
        for pos in np.array_split(rng.permutation(len(xt)),int(np.ceil(len(xt)/cfg['batch_size']))):
            idx=torch.as_tensor(pos,device=device)
            _,aux=net(xt[idx],return_aux=True)
            target=yt[idx]
            loss=((aux['global_center']-target.mean(1))**2).mean()+((aux['global_half_range']-(target[:,1]-target[:,0])/2)**2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            pred=net(xv).cpu().numpy()
        er=(pred[:,1]-pred[:,0]-yv[:,1]+yv[:,0])/2
        scores=dict(endpoint_mae=float(np.abs(pred-yv).mean()),width_mse=float(np.mean(er**2)),width_mae=float(np.abs(er).mean()))
        records.append(dict(epoch=epoch,**scores))
        improving=[k for k in best if scores[k]<best[k]]
        if epoch==cfg['epochs']:improving.append('last')
        if improving:
            state=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,seed=seed,
                       scaler_mean=mu,scaler_std=sd,config=cfg['model_config'],scores=scores,
                       rng_numpy=rng.bit_generator.state,rng_torch=torch.get_rng_state(),
                       rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
            for key in improving:
                if key!='last':best[key]=scores[key]
                torch.save(state,directory/f'base_{key}.pt')
    pd.DataFrame(records).to_csv(directory/'base_history.csv',index=False)
    predictions={}
    for key in BASE_RULES:
        state=torch.load(directory/f'base_{key}.pt',map_location=device,weights_only=False)
        net.load_state_dict(state['model'])
        predictions[key]=predict_base(net,normalized,device)
    np.savez_compressed(directory/'base_predictions.npz',**predictions)
    return predictions


def fit_ridge(a,f,cfg):
    x=a['x'][:,5,:].astype(np.float64)
    y=(a['y'][:,1]-a['y'][:,0])/2
    mu=x[f['T']].mean(0);sd=np.maximum(x[f['T']].std(0),1e-6)
    z=(x-mu)/sd
    intercept=y[f['T']].mean()
    best=None
    for alpha in cfg['ridge_alphas']:
        coef=np.linalg.solve(z[f['T']].T@z[f['T']]+alpha*np.eye(20),z[f['T']].T@(y[f['T']]-intercept))
        pred=np.maximum(intercept+z@coef,cfg['scale_floor'])
        mse=float(np.mean((pred[f['V']]-y[f['V']])**2))
        if best is None or mse<best['val_mse']:
            best=dict(alpha=alpha,coef=coef,intercept=float(intercept),mean=mu,std=sd,val_mse=mse)
            predictions=pred
    return predictions,best


def train(max_runs=None):
    verify()
    cfg,folds=config_and_folds();a=arrays()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    completed=0
    for fold,f in enumerate(folds,1):
        fold_dir=OUT/f'fold{fold:02d}';fold_dir.mkdir(exist_ok=True)
        ridge,ridge_state=fit_ridge(a,f,cfg)
        dump(fold_dir/'ridge.json',ridge_state)
        np.save(fold_dir/'ridge_predictions.npy',ridge)
        for seed in cfg['seeds']:
            directory=fold_dir/f'seed{seed}';directory.mkdir(exist_ok=True)
            if (directory/'complete.json').exists():
                for name,digest in read(directory/'complete.json')['files'].items():assert sha(directory/name)==digest
                print(f'Verified existing fold={fold} seed={seed}',flush=True)
                continue
            started=time.time()
            print(f'Training fold={fold} seed={seed} T={len(f["T"])}',flush=True)
            base=fit_base(a,f,cfg,seed,directory,device)
            s=np.maximum((base['width_mse'][:,1]-base['width_mse'][:,0])/2,cfg['scale_floor']).astype(np.float64)
            y=(a['y'][:,1].astype(np.float64)-a['y'][:,0])/2
            x=np.column_stack([a['x'][:,5,:],np.log(s)])
            multipliers=constant_multipliers(y[f['Cfit']],s[f['Cfit']])
            qpred=dict(constant_scale=s[:,None]*multipliers)
            dump(directory/'constant.json',dict(multipliers=multipliers))
            mu=x[f['Cfit']].mean(0);sd=np.maximum(x[f['Cfit']].std(0),1e-6)
            z=(x-mu)/sd
            lin=[];linstate=[]
            for tau in TAUS:
                reg=QuantileRegressor(quantile=tau,alpha=cfg['linear_quantile_alpha'],solver='highs').fit(z[f['Cfit']],100*y[f['Cfit']])
                lin.append(reg.predict(z)/100)
                linstate.append(dict(tau=float(tau),coef=reg.coef_,intercept=float(reg.intercept_)))
            lin=np.column_stack(lin)
            qpred['linear_quantile']=np.sort(np.maximum(lin,cfg['scale_floor']),axis=1)
            dump(directory/'linear.json',dict(models=linstate,mean=mu,std=sd,
                 adjustment_fraction_E=float(np.any(np.abs(qpred['linear_quantile'][f['E']]-lin[f['E']])>1e-12,axis=1).mean())))
            for name,conditional in [('direct_same_info',False),('conditional_scale',True)]:
                pred,state,history=fit_quantiles(x,100*y,100*s,f['Cfit'],f['Cval'],seed,conditional,device,
                    cfg['epochs'],cfg['batch_size'],cfg['lr'],cfg['weight_decay'])
                qpred[name]=pred/100
                torch.save(state,directory/f'{name}.pt')
                pd.DataFrame(history).to_csv(directory/f'{name}_history.csv',index=False)
            np.savez_compressed(directory/'quantile_predictions.npz',**qpred)
            dump(directory/'complete.json',dict(fold=fold,seed=seed,seconds=time.time()-started,
                 files={p.name:sha(p) for p in directory.iterdir() if p.is_file() and p.name!='complete.json'}))
            completed+=1
            print(f'Completed fold={fold} seed={seed} seconds={time.time()-started:.1f}',flush=True)
            if max_runs and completed>=max_runs:return
    paths=list(OUT.glob('fold*/seed*/complete.json'))
    assert len(paths)==len(folds)*len(cfg['seeds'])
    dump(OUT/'training_seal.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.glob('fold*/**/*') if p.is_file()})
    print('ALL_TRAINING_COMPLETE',flush=True)


def collect_predictions():
    cfg,folds=config_and_folds();a=arrays()
    rows=[];points=[];calibration=[]
    y=(a['y'][:,1].astype(float)-a['y'][:,0])/2
    c=a['y'].mean(1)
    for fold,f in enumerate(folds,1):
        ordinary,extreme=np.quantile(y[f['T']],[.5,.9])
        for seed in cfg['seeds']:
            d=OUT/f'fold{fold:02d}'/f'seed{seed}'
            with np.load(d/'base_predictions.npz') as b:
                base={k:b[k].copy() for k in b.files}
            center=base['endpoint_mae'].mean(1)
            s=np.maximum(np.diff(base['width_mse'],axis=1).ravel()/2,cfg['scale_floor'])
            cuts=np.quantile(s[f['Cfit']],[1/3,2/3])
            with np.load(d/'quantile_predictions.npz') as q:
                for name in q.files:
                    for i in f['E']:
                        for j,tau in enumerate(TAUS):
                            pred=float(q[name][i,j])
                            rows.append(dict(fold=fold,seed=seed,index=int(i),date=a['dates'][i],target_date=a['target_dates'][i],model=name,tau=float(tau),
                                actual=y[i],predicted=pred,center=center[i],actual_center=float(c[i]),
                                ordinary=bool(y[i]<=ordinary),extreme=bool(y[i]>extreme),
                                onset=bool(y[i]>extreme and y[i-1]<=extreme),state=int(np.searchsorted(cuts,s[i])),
                                pinball=max(tau*(y[i]-pred),(tau-1)*(y[i]-pred)),
                                over=max(pred-y[i],0),under=max(y[i]-pred,0),
                                covered=bool(pred>=y[i]+abs(float(c[i])-float(center[i])))))
            pmap={k:np.diff(v,axis=1).ravel()/2 for k,v in base.items()}
            pmap['range_ridge']=np.load(OUT/f'fold{fold:02d}/ridge_predictions.npy')
            pmap['lag1']=a['x'][:,5,-1]/2
            pmap['rolling20']=a['x'][:,5,:].mean(1)/2
            for name,p in pmap.items():
                for i in f['E']:
                    points.append(dict(fold=fold,seed=seed,index=int(i),date=a['dates'][i],model=name,
                        actual=y[i],predicted=float(p[i]),center=float(center[i]),actual_center=float(c[i]),state=int(np.searchsorted(cuts,s[i]))))
    return pd.DataFrame(rows),pd.DataFrame(points)


def paired_bootstrap(df,cfg):
    # Resample dates within each fold; each date contains seed-averaged loss differences.
    avg=df[df.tau==.9].groupby(['fold','index','model']).pinball.mean().unstack('model')
    differences=np.column_stack([avg.conditional_scale-avg[c] for c in cfg['primary_comparators']])
    results=[]
    fold_ids=avg.index.get_level_values('fold').to_numpy()
    for block in cfg['bootstrap_blocks']:
        rng=np.random.default_rng(cfg['bootstrap_seed']+block)
        totals=np.zeros((cfg['bootstrap_repetitions'],len(cfg['primary_comparators'])))
        for fold in sorted(set(fold_ids)):
            values=differences[fold_ids==fold];n=len(values)
            starts=rng.integers(0,n,size=(cfg['bootstrap_repetitions'],int(np.ceil(n/block))))
            idx=((starts[:,:,None]+np.arange(block)[None,None,:])%n).reshape(len(starts),-1)[:,:n]
            totals+=values[idx].sum(axis=1)
        boot=totals/len(avg)
        for j,comparator in enumerate(cfg['primary_comparators']):
            lo,hi=np.percentile(boot[:,j],cfg['simultaneous_interval_percentiles'])
            foldmeans=[float(differences[fold_ids==f,j].mean()) for f in sorted(set(fold_ids))]
            results.append(dict(comparator=comparator,block=block,difference=float(differences[:,j].mean()),
                lower=float(lo),upper=float(hi),improved_folds=sum(v<0 for v in foldmeans),fold_differences=foldmeans,
                recent_difference=float(differences[fold_ids>=5,j].mean())))
    return results


def evaluate():
    verify()
    seal=read(OUT/'training_seal.json')
    for name,digest in seal.items():assert sha(OUT/name)==digest,name
    cfg,_=config_and_folds()
    df,point=collect_predictions()
    df.to_csv(OUT/'evaluation_predictions.csv',index=False)
    point.to_csv(OUT/'point_predictions.csv',index=False)
    summary=[]
    for (model,tau),g in df.groupby(['model','tau']):
        ex=g[g.extreme];ordinary=g[g.ordinary];onset=g[g.onset]
        summary.append(dict(model=model,tau=tau,pinball=float(g.pinball.mean()),
            mean_predicted=float(g.predicted.mean()),exceedance=float((g.actual>g.predicted).mean()),
            full_interval_coverage=float(g.covered.mean()),ordinary_over=float(ordinary.over.mean()),
            extreme_under=float(ex.under.mean()),extreme_ratio=float(ex.predicted.mean()/ex.actual.mean()),
            extreme_under_fraction=float((ex.actual>ex.predicted).mean()),onset_under=float(onset.under.mean()),
            extreme_unique_days=int(ex['index'].nunique()),onset_unique_days=int(onset['index'].nunique())))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'quantile_summary.csv',index=False)
    df.groupby(['fold','model','tau']).agg(pinball=('pinball','mean'),mean_predicted=('predicted','mean')).reset_index().to_csv(OUT/'fold_summary.csv',index=False)
    df.groupby(['fold','seed','model','tau']).pinball.mean().reset_index().to_csv(OUT/'seed_summary.csv',index=False)
    state=df.assign(exceed=(df.actual>df.predicted).astype(float)).groupby(['model','tau','state']).agg(n=('pinball','size'),exceedance=('exceed','mean'),pinball=('pinball','mean')).reset_index()
    state.to_csv(OUT/'state_calibration.csv',index=False)
    prows=[]
    for (model,seed),g in point.groupby(['model','seed']):
        residual=g.predicted-g.actual
        corr=float(np.corrcoef(g.actual,g.predicted)[0,1]);sr=float(g.predicted.std()/g.actual.std())
        prows.append(dict(model=model,seed=seed,mae=float(abs(residual).mean()),mse=float((residual**2).mean()),
            bias=float(residual.mean()),correlation=corr,std_ratio=sr,calibration_slope=corr/sr,
            endpoint_mae_fixed_center=float(np.maximum(abs(residual),abs(g.center-g.actual_center)).mean())))
    pd.DataFrame(prows).to_csv(OUT/'point_summary.csv',index=False)
    point.assign(residual=point.actual-point.predicted).groupby(['model','state']).agg(residual=('residual','mean'),n=('residual','size')).reset_index().to_csv(OUT/'point_state_calibration.csv',index=False)
    boot=paired_bootstrap(df,cfg);dump(OUT/'bootstrap.json',boot)
    means=summary.groupby('model').pinball.mean()
    ordinary=summary[summary.tau==.9].set_index('model').ordinary_over
    gates=dict(primary=all(r['difference']<0 and r['upper']<0 for r in boot if r['block']==20),
        folds=all(r['improved_folds']>=cfg['minimum_improved_folds'] for r in boot if r['block']==20),
        recent=all(r['recent_difference']<=0 for r in boot if r['block']==20),
        mean_quantiles=all(means['conditional_scale']<=means[c] for c in cfg['primary_comparators']),
        ordinary=bool(ordinary['conditional_scale']<=1.05*ordinary['constant_scale']),
        robust60=all(r['upper']<0 for r in boot if r['block']==60))
    dump(OUT/'decision.json',dict(gates=gates,advance=all(gates.values()),ordinary_ratio=float(ordinary['conditional_scale']/ordinary['constant_scale']),
         status=cfg['evaluation_status']))
    print(summary.to_string(index=False),flush=True)
    print(json.dumps(dict(gates=gates,advance=all(gates.values()))),flush=True)


def audit():
    verify();cfg,folds=config_and_folds();a=arrays()
    for name,digest in read(OUT/'training_seal.json').items():assert sha(OUT/name)==digest,name
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(4)
    maxerr=0.;count=0
    for fold,f in enumerate(folds,1):
        for seed in cfg['seeds']:
            d=OUT/f'fold{fold:02d}'/f'seed{seed}'
            with np.load(d/'base_predictions.npz') as b:
                base={k:b[k].copy() for k in b.files}
            for key in BASE_RULES:
                st=torch.load(d/f'base_{key}.pt',map_location=device,weights_only=False)
                net=CopperIntervalPredictor(CopperIntervalPredictorConfig(**st['config'])).to(device)
                net.load_state_dict(st['model'])
                z=((a['x']-st['scaler_mean'][None,:,None])/st['scaler_std'][None,:,None]).astype(np.float32)
                pred=predict_base(net,z,device)
                error=float(np.max(abs(pred-base[key])));assert error<1e-7,error
                maxerr=max(maxerr,error);count+=pred.size
            s=np.maximum(np.diff(base['width_mse'],axis=1).ravel()/2,cfg['scale_floor']).astype(np.float64)
            x=np.column_stack([a['x'][:,5,:],np.log(s)])
            with np.load(d/'quantile_predictions.npz') as q:
                constants=np.array(read(d/'constant.json')['multipliers'])
                assert np.allclose(q['constant_scale'],s[:,None]*constants,rtol=0,atol=1e-12)
                lin=read(d/'linear.json');z=(x-np.array(lin['mean']))/np.array(lin['std'])
                pred=np.column_stack([(z@np.array(m['coef'])+m['intercept'])/100 for m in lin['models']])
                pred=np.sort(np.maximum(pred,cfg['scale_floor']),axis=1)
                assert np.allclose(pred,q['linear_quantile'],rtol=0,atol=1e-10)
                for name in ['direct_same_info','conditional_scale']:
                    st=torch.load(d/f'{name}.pt',map_location=device,weights_only=False)
                    net=OrderedQuantiles(initial=st['initial']).to(device);net.load_state_dict(st['model']);net.eval()
                    z=torch.tensor((x-st['scaler_mean'])/st['scaler_std'],dtype=torch.float32,device=device)
                    with torch.no_grad():
                        p=net(z,torch.tensor(100*s,dtype=torch.float32,device=device) if st['conditional'] else None).cpu().numpy()/100
                    error=float(np.max(abs(p-q[name])));assert error<1e-7,error
                    assert np.all(np.diff(p,axis=1)>=0) and np.all(p>0)
                    maxerr=max(maxerr,error);count+=p.size
            print(f'Audited fold={fold} seed={seed}',flush=True)
    df=pd.read_csv(OUT/'evaluation_predictions.csv')
    independent=np.where(df.actual>=df.predicted,df.tau*(df.actual-df.predicted),(1-df.tau)*(df.predicted-df.actual))
    assert np.allclose(independent,df.pinball,rtol=0,atol=1e-14)
    assert df.groupby(['seed','model','tau'])['index'].nunique().eq(1200).all()
    assert df.groupby(['fold','seed','index']).center.nunique().eq(1).all()
    assert set(df.date)==set(a['dates'][-1200:])
    # Compare the cached daily targets to a separate direct OHLC calculation.
    raw=pd.read_csv(OUT/'raw_prefix.csv',parse_dates=['date']).set_index('date')
    for row in df.drop_duplicates('index').itertuples():
        target=raw.loc[pd.Timestamp(row.target_date)]
        independent_half=(target.high-target.low)/(2*raw.loc[pd.Timestamp(row.date),'close'])
        assert abs(independent_half-row.actual)<1e-8
    original=pd.read_csv(ROOT/'outputs/models/cnn_only_range_width_specialist_expanded_fixed_holdout_eoi_disabled_seed42/evaluation/test_predictions.csv')
    idx=pd.Index(a['dates']).get_indexer(original.date)
    assert np.all(idx>=0)
    assert np.allclose(a['y'][idx],original[['actual_low_return','actual_high_return']],rtol=0,atol=1e-8)
    dump(OUT/'audit.json',dict(passed=True,reloaded_forward_values=count,max_abs_forward_difference=maxerr,
        scored_unique_dates=1200,old_target_rows_matched=len(original),loss_rows=len(df),
        independent_price_targets_verified=True,centers_fixed=True,seals_verified=True))
    print('AUDIT_PASSED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','train','evaluate','audit'])
    parser.add_argument('--max-runs',type=int)
    args=parser.parse_args()
    if args.command=='train':train(args.max_runs)
    else:globals()[args.command]()
