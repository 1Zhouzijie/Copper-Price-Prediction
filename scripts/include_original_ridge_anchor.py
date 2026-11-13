"""Retain the pre-existing five-alpha Ridge benchmark beside the new search.

No retraining or post-evaluation hyperparameter selection: replay the previously
saved coefficients and predictions from the original experiment on identical dates.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/experiments/interval_model_benchmark_20261028'
OLD=ROOT/'outputs/experiments/width_quantile_20261018'


def main():
    p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    old_seal=json.loads((OLD/'training_seal.json').read_text(encoding='utf-8'))
    with np.load(OLD/'data.npz') as a:
        x=a['x'][:,5,:].astype(float);y=(a['y'][:,1].astype(float)-a['y'][:,0])/2
        dates=a['dates'];target_dates=a['target_dates']
    frames=[];audit=[]
    for fold in p['folds']:
        n=fold['fold'];d=OLD/f'fold{n:02}'
        for filename in ['ridge.json','ridge_predictions.npy']:
            path=d/filename
            assert hashlib.sha256(path.read_bytes()).hexdigest()==old_seal[path.relative_to(OLD).as_posix()]
        s=json.loads((d/'ridge.json').read_text())
        pred=np.maximum(s['intercept']+((x-np.array(s['mean']))/np.array(s['std']))@np.array(s['coef']),1e-6)
        np.testing.assert_allclose(pred,np.load(d/'ridge_predictions.npy'),rtol=1e-12,atol=1e-15)
        grid=pd.read_csv(OUT/f'fold{n:02}'/'width/Ridge/validation_grid.csv')
        original=grid[grid.alpha<=100]
        assert original.loc[original.val_mse.idxmin(),'alpha']==s['alpha']
        for stage in ['V','E']:
            ix=np.arange(*fold['indices'][stage])
            frames.append(pd.DataFrame(dict(fold=n,target='width',model='Ridge_original_grid',seed=-1,
                stage=stage,index=ix,date=dates[ix],target_date=target_dates[ix],actual=y[ix],predicted=pred[ix])))
        audit.append(dict(fold=n,original_alpha=s['alpha'],replay_exact=True))
    anchor=pd.concat(frames,ignore_index=True)
    anchor.to_csv(OUT/'original_ridge_predictions.csv',index=False)
    combined=pd.concat([pd.read_csv(OUT/'predictions.csv'),anchor],ignore_index=True)
    combined.to_csv(OUT/'comparison_predictions.csv',index=False)
    g=anchor[anchor.stage=='E'];error=g.actual-g.predicted
    row=dict(target='width',model='Ridge_original_grid',mae_pp=100*error.abs().mean(),mae_seed_sd=np.nan,
        rmse_pp=100*np.sqrt((error**2).mean()),corr=g.actual.corr(g.predicted),corr_seed_sd=np.nan,seeds=1)
    sm=pd.concat([pd.read_csv(OUT/'summary.csv'),pd.DataFrame([row])],ignore_index=True)
    sm.to_csv(OUT/'comparison_summary.csv',index=False)
    foldrows=[]
    for f,s in g.groupby('fold'):
        foldrows.append(dict(target='width',model='Ridge_original_grid',fold=f,mae_pp=100*(s.actual-s.predicted).abs().mean(),corr=s.actual.corr(s.predicted)))
    pd.concat([pd.read_csv(OUT/'fold_metrics.csv'),pd.DataFrame(foldrows)],ignore_index=True).to_csv(OUT/'comparison_fold_metrics.csv',index=False)
    e=combined[(combined.stage=='E')&(combined.target=='width')].copy()
    e['loss']=100*(e.actual-e.predicted).abs()
    losses=e.groupby(['model','index']).loss.mean().unstack('model').sort_index()
    intervals=[]
    for model in ['Ridge','SVR','RF','XGBoost','MLP','CNN']:
        delta=(losses[model]-losses.Ridge_original_grid).to_numpy()
        for block in p['bootstrap_blocks']:
            rng=np.random.default_rng(p['bootstrap_seed']);draws=[]
            for _ in range(p['bootstrap_repetitions']):
                starts=rng.integers(0,len(delta)-block+1,size=int(np.ceil(len(delta)/block)))
                ix=(starts[:,None]+np.arange(block)).ravel()[:len(delta)]
                draws.append(delta[ix].mean())
            lo,hi=np.quantile(draws,[.025,.975])
            intervals.append(dict(target='width',model=model,baseline='Ridge_original_grid',block=block,mae_diff_pp=delta.mean(),ci_low=lo,ci_high=hi))
    pd.concat([pd.read_csv(OUT/'paired_mae_intervals.csv'),pd.DataFrame(intervals)],ignore_index=True).to_csv(OUT/'comparison_paired_mae_intervals.csv',index=False)
    (OUT/'original_ridge_anchor_audit.json').write_text(json.dumps(dict(status='passed',source=p['source'],
        action='Existing five-alpha benchmark retained; no refitting or evaluation-based selection; new seven-alpha results unchanged',folds=audit),indent=2)+'\n')
    print(sm.to_string(index=False))


if __name__=='__main__':main()
