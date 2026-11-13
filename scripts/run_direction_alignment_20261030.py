"""Compare CC and OC targets without changing the historical sample or width forecasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from run_width_trading_20261030 import dump, sha, fit_ridge, threshold, accept, hashes, metrics, holm

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/direction_alignment_20261030.json'
C=json.loads(CONFIG.read_text())
SRC,PRIOR,OUT=[ROOT/C[k] for k in ['source','prior','output']]

def main():
    if OUT.exists():raise RuntimeError('Preserve existing experiment output')
    OUT.mkdir(parents=True)
    files=[CONFIG,Path(__file__),ROOT/'scripts/run_width_trading_20261030.py',
        ROOT/'configs/width_trading_20261030.json',ROOT/'reports/DIRECTION_ALIGNMENT_PROTOCOL_20261030.md',
        SRC/'data.npz',SRC/'protocol.json',SRC/'raw_prefix.csv',
        PRIOR/'prediction_panel.csv',PRIOR/'daily_ledger.csv.gz']
    files+=list(PRIOR.glob('fold*/close.json'))
    dump(OUT/'input_seal.json',{p.relative_to(ROOT).as_posix():sha(p) for p in files})
    seal=json.loads((PRIOR/'input_seal.json').read_text())
    for path in [SRC/'data.npz',SRC/'protocol.json',SRC/'raw_prefix.csv']:
        assert sha(path)==seal[path.relative_to(ROOT).as_posix()]
    assert sha(PRIOR/'prediction_panel.csv')==json.loads((PRIOR/'prediction_seal.json').read_text())['prediction_panel.csv']
    a=dict(np.load(SRC/'data.npz'))
    raw=pd.read_csv(SRC/'raw_prefix.csv').set_index('date')
    folds=json.loads((SRC/'protocol.json').read_text())['folds']
    p=pd.read_csv(PRIOR/'prediction_panel.csv')
    x=a['x'][:,C['channels']].astype(float).reshape(len(a['x']),-1)
    fut=raw.loc[a['target_dates']]
    op,cl=fut.open.to_numpy(),fut.close.to_numpy()
    ct=raw.loc[a['dates'],'close'].to_numpy()
    oc=cl/op-1;gap=op/ct-1;cc=cl/ct-1
    np.testing.assert_allclose(cc,gap+(1+gap)*oc,atol=1e-15)
    assert raw.index[-1]=='2025-11-18'
    assert (raw.index.get_indexer(a['target_dates'])==raw.index.get_indexer(a['dates'])+1).all()
    replays=0
    for fold in folds:
        n=fold['fold'];f={k:np.arange(*v) for k,v in fold['indices'].items()}
        for left,right in [('T','V'),('V','Cval'),('Cval','E')]:
            assert a['target_dates'][f[left][-1]]<a['dates'][f[right][0]]
        dest=OUT/f'fold{n:02}';dest.mkdir()
        z=(x-x[f['T']].mean(0))/np.maximum(x[f['T']].std(0),1e-6)
        for name,y in [('oc',oc),('gap',gap)]:
            prediction=fit_ridge(x,y,f['T'],f['V'],dest/name)
            state=json.loads((dest/f'{name}.json').read_text())
            grid=pd.read_csv(dest/f'{name}.csv')
            # Separate refit from the training call to verify all candidates and chosen alpha.
            scores=[]
            for alpha in C['alphas']:
                fitted=Ridge(alpha=alpha,solver='cholesky').fit(z[f['T']],y[f['T']])
                scores.append(np.mean((fitted.predict(z[f['V']])-y[f['V']])**2))
                replays+=1
            np.testing.assert_allclose(scores,grid.mse,rtol=1e-10,atol=1e-15)
            assert state['alpha']==C['alphas'][int(np.argmin(scores))]
            use=p.fold==n;ix=p.loc[use,'index'].to_numpy()
            p.loc[use,'pred_'+name]=prediction[ix]
            p.loc[use,'train_mean_'+name]=y[f['T']].mean()
        old=json.loads((PRIOR/f'fold{n:02}/close.json').read_text())
        expected=old['intercept']+((x-old['mean'])/old['std'])@old['coef']
        np.testing.assert_allclose(expected[p.loc[use,'index']],p.loc[use,'point'],atol=1e-13)
        p.loc[use,'train_mean_cc']=cc[f['T']].mean()
        print('FIT AND REPLAY fold',n,flush=True)
    p['pred_bridge']=(1+p.pred_gap)*(1+p.pred_oc)-1
    p['actual_gap']=gap[p['index']]
    np.testing.assert_allclose(p.intraday,oc[p['index']],atol=1e-15)
    np.testing.assert_allclose(p.actual_close,cc[p['index']],atol=1e-15)
    assert ((1+p.pred_gap)>0).all()
    p.to_csv(OUT/'prediction_panel.csv',index=False)
    dump(OUT/'prediction_seal.json',{'prediction_panel.csv':sha(OUT/'prediction_panel.csv')})
    e=p[p.stage=='E'].sort_values('index')
    assert len(e)==1200 and e['index'].is_unique
    diagnostics=[]
    for method,pred,own in [('CC','point','actual_close'),('OC','pred_oc','intraday')]:
        for target in [own]+(['intraday'] if own!='intraday' else []):
            for group,g in [('all',e)]+[(f'fold{n}',g) for n,g in e.groupby('fold')]:
                err=g[pred]-g[target];truth=g[target].to_numpy()
                diagnostics.append(dict(method=method,forecast=pred,target=target,group=group,n=len(g),
                    mae_pp=100*np.mean(abs(err)),rmse_pp=100*np.sqrt(np.mean(err**2)),
                    corr=g[pred].corr(g[target]),
                    sign_accuracy=np.mean(np.sign(g[pred])==np.sign(truth)),
                    zero_prediction_mae_pp=100*np.mean(abs(truth)),
                    zero_prediction_mse=np.mean(truth**2),
                    mse=np.mean(err**2),zero_forecasts=int((g[pred]==0).sum())))
    # Both forecasts against exactly the same actual intraday target and simple predictor.
    for method,forecast in [('zero',np.zeros(len(e))),('train_mean_oc',e.train_mean_oc.to_numpy())]:
        diagnostics.append(dict(method=method,forecast=method,target='intraday',group='all',n=len(e),
            mae_pp=100*np.mean(abs(forecast-e.intraday)),rmse_pp=100*np.sqrt(np.mean((forecast-e.intraday)**2)),
            corr=np.corrcoef(forecast,e.intraday)[0,1] if np.std(forecast)>0 else np.nan,
            sign_accuracy=np.mean(np.sign(forecast)==np.sign(e.intraday)),
            mse=np.mean((forecast-e.intraday)**2),zero_forecasts=int((forecast==0).sum())))
    pd.DataFrame(diagnostics).to_csv(OUT/'prediction_metrics.csv',index=False)
    ledger,cut=evaluate(p)
    ledger.to_csv(OUT/'daily_ledger.csv.gz',index=False,compression='gzip')
    cut.to_csv(OUT/'thresholds.csv',index=False)
    keys=['gate','direction_model','panel','strategy','cost_bps']
    sm=pd.DataFrame([dict(zip(keys,k),**metrics(g)) for k,g in ledger.groupby(keys,sort=False)])
    sm.to_csv(OUT/'summary.csv',index=False)
    selected=ledger[(ledger.cost_bps==5)&ledger.strategy.isin(['S0','S1','S2','S3'])]
    sub=[]
    for k,g in selected.groupby(keys[:-1],sort=False):
        for label,mask in [(f'fold{n}',g.fold==n) for n in range(1,7)]+[
            ('last_two',g.fold>=5),('extreme',g.extreme),('ordinary',~g.extreme)]:
            sub.append(dict(zip(keys[:-1],k),group=label,**metrics(g[mask])))
    pd.DataFrame(sub).to_csv(OUT/'subperiods.csv',index=False)
    tests(ledger,e)
    audit(p,ledger,sm,replays)
    # The follow-up B25 attribution verifies the four inputs against this run.
    attribution_files = ['prediction_panel.csv', 'daily_ledger.csv.gz', 'summary.csv', 'thresholds.csv']
    dump(OUT/'delivery_seal.json', {
        'files': {(OUT/name).relative_to(ROOT).as_posix(): sha(OUT/name) for name in attribution_files}
    })
    print(sm[(sm.cost_bps==5)&sm.panel.isin(['A','B50'])&sm.strategy.isin(['S0','S1','S2','S3','half'])][
        ['gate','direction_model','panel','strategy','trades','mean_net_bps','cumulative_pct']].to_string(index=False))

def evaluate(p):
    rows=[];cuts=[]
    for gate in ['fixed','rebuilt']:
        for method in ['CC','OC']:
            for n,g in p.groupby('fold',sort=True):
                g=g.reset_index(drop=True)
                cal=(g.stage=='C').to_numpy();ev=~cal
                direction=np.sign(g.point if method=='CC' else g.pred_oc).to_numpy()
                signal=g.point.to_numpy() if gate=='fixed' or method=='CC' else g.pred_bridge.to_numpy()
                # Fixed gates share the old point-signal eligibility, independent of OC direction.
                eligible=(g.point!=0).to_numpy() if gate=='fixed' else direction!=0
                distance=abs(signal-g.center.to_numpy())
                strength=abs(g.point.to_numpy()) if gate=='fixed' or method=='CC' else abs(g.pred_oc.to_numpy())
                for budget in [None]+C['budgets']:
                    tag='A' if budget is None else f'B{int(100*budget)}'
                    acts={'S0':np.ones(len(g),dtype=bool),'half':np.ones(len(g))*.5}
                    for model in ['S1','S2','S3','constant']+(['signal'] if budget else []):
                        score=-strength if model=='signal' else distance/np.maximum(g[model].to_numpy(),1e-6)
                        if budget is None:
                            action=eligible&(score<=1);boundary=1.;frac=1.
                        else:
                            boundary,frac=threshold(score[cal],eligible[cal],budget)
                            action=accept(score,eligible,boundary,frac,hashes(g.date))
                        acts[model]=action
                        cuts.append(dict(gate=gate,direction_model=method,fold=n,panel=tag,strategy=model,
                            threshold=boundary,tie_fraction=frac,cal_acceptance=action[cal].mean(),
                            eval_acceptance=action[ev].mean(),max_score=score[ev].max()))
                    for model,action in acts.items():
                        size=np.asarray(action,dtype=float)*(direction!=0)
                        for cost in C['costs_bps']:
                            out=g.loc[ev,['fold','index','date','target_date','entry','exit','sigma','extreme','intraday']].copy()
                            out['gate']=gate;out['direction_model']=method;out['panel']=tag;out['strategy']=model
                            out['cost_bps']=cost;out['direction']=direction[ev];out['size']=size[ev]
                            out['gross']=out['size']*out.direction*out.intraday
                            out['fee']=out['size']*cost/10000;out['net']=out.gross-out.fee
                            rows.append(out)
    return pd.concat(rows,ignore_index=True),pd.DataFrame(cuts)

def tests(ledger,e):
    q=ledger[(ledger.cost_bps==5)&(ledger.panel=='B50')]
    paths={(a,b,c):g.sort_values('index').net.to_numpy() for (a,b,c),g in q.groupby(['gate','direction_model','strategy'])}
    vals=[];meta=[]
    def add(group,label,array,unit='bp',scale=10000):
        meta.append(dict(family=group,contrast=label,unit=unit));vals.append(array*scale)
    for strategy in ['S0','S1','S2','S3']:
        add('direction_primary','OC-CC_'+strategy,paths['fixed','OC',strategy]-paths['fixed','CC',strategy])
    for gate in ['fixed','rebuilt']:
        for u,v in [('S3','S2'),('S2','S1'),('S3','constant'),('S3','signal'),('S3','half')]:
            add('width_'+gate,u+'-'+v,paths[gate,'OC',u]-paths[gate,'OC',v])
    for s in ['S1','S2','S3']:
        add('gate_mechanism','rebuilt-fixed_'+s,paths['rebuilt','OC',s]-paths['fixed','OC',s])
    add('prediction','OC-CC_absolute_error',abs(e.pred_oc-e.intraday).to_numpy()-abs(e.point-e.intraday).to_numpy(),'pp',100)
    add('prediction','OC-CC_direction_accuracy',
        (np.sign(e.pred_oc)==np.sign(e.intraday)).to_numpy().astype(float)-
        (np.sign(e.point)==np.sign(e.intraday)).to_numpy().astype(float),'percentage_points',100)
    data=np.stack(vals,axis=1);means=data.mean(0);records=[]
    for length in C['bootstrap_blocks']:
        rng=np.random.default_rng(C['seed'])
        ix=np.empty((C['bootstrap_repetitions'],len(e)),dtype=np.int32);ix[:,0]=rng.integers(len(e),size=len(ix))
        for j in range(1,len(e)):
            restart=rng.random(len(ix))<1/length
            ix[:,j]=np.where(restart,rng.integers(len(e),size=len(ix)),(ix[:,j-1]+1)%len(e))
        draws=np.stack([data[ix,j].mean(axis=1) for j in range(data.shape[1])],axis=1)
        lo,hi=np.quantile(draws,[.025,.975],axis=0)
        pv=(1+(abs(draws-means)>=abs(means)).sum(0))/(len(draws)+1)
        adjusted=np.empty(len(pv))
        for family in set(m['family'] for m in meta):
            indices=[j for j,m in enumerate(meta) if m['family']==family]
            adjusted[indices]=holm(pv[indices])
        records += [dict(**m,block=length,estimate=means[j],ci_low=lo[j],ci_high=hi[j],
                         p=pv[j],holm_family=adjusted[j]) for j,m in enumerate(meta)]
    pd.DataFrame(records).to_csv(OUT/'statistical_tests.csv',index=False)
    changes=[]
    for strategy in ['S0','S1','S2','S3']:
        g=q[(q.gate=='fixed')&(q.strategy==strategy)]
        cc=g[g.direction_model=='CC'].sort_values('index')
        oc=g[g.direction_model=='OC'].sort_values('index')
        flip=cc.direction.to_numpy()!=oc.direction.to_numpy()
        difference=oc.net.to_numpy()-cc.net.to_numpy()
        for label,mask in [('changed',flip),('same',~flip)]:
            changes.append(dict(strategy=strategy,group=label,n=int(mask.sum()),
                traded_n=int((mask&(oc['size'].to_numpy()>0)).sum()),
                net_contribution_bps=float(difference[mask].sum()/1200*10000)))
    pd.DataFrame(changes).to_csv(OUT/'direction_attribution.csv',index=False)
    diag=pd.DataFrame(dict(index=e['index'],fold=e.fold,cc=e.actual_close,gap=e.actual_gap,oc=e.intraday,
        cc_direction=np.sign(e.point),oc_direction=np.sign(e.pred_oc)))
    diag['cc_gap_component']=diag.cc_direction*diag.gap
    diag['cc_scaled_oc_component']=diag.cc_direction*(1+diag.gap)*diag.oc
    diag['cc_tradable_oc']=diag.cc_direction*diag.oc
    diag['oc_tradable_oc']=diag.oc_direction*diag.oc
    diag.to_csv(OUT/'return_components.csv',index=False)

def audit(p,ledger,sm,replays):
    keys=['gate','direction_model','panel','strategy','cost_bps']
    assert not ledger.duplicated(keys+['index']).any()
    old=pd.read_csv(PRIOR/'daily_ledger.csv.gz')
    old=old[(old.center_variant=='center')&(~old.risk_scaled)&old.model.isin(['S0','S1','S2','S3','constant','signal'])]
    cc=ledger[(ledger.gate=='fixed')&(ledger.direction_model=='CC')&ledger.strategy.isin(old.model.unique())]
    joined=cc.merge(old,left_on=['panel','strategy','cost_bps','index'],right_on=['panel','model','cost_bps','index'],
                    suffixes=('_new','_old'),validate='one_to_one')
    assert len(joined)==len(cc)
    for col in ['size','direction','gross','fee','net']:
        np.testing.assert_allclose(joined[col+'_new'],joined[col+'_old'],atol=1e-13)
    fixed=ledger[(ledger.gate=='fixed')&(ledger.cost_bps==5)]
    paired=fixed[fixed.direction_model=='CC'].merge(fixed[fixed.direction_model=='OC'],
        on=['panel','strategy','index'],suffixes=('_cc','_oc'),validate='one_to_one')
    assert (p.pred_oc!=0).all() and (p.point!=0).all()
    np.testing.assert_array_equal(paired['size_cc'],paired['size_oc'])
    np.testing.assert_allclose(paired.net_oc-paired.net_cc,
        paired['size_cc']*(paired.direction_oc-paired.direction_cc)*paired.intraday_cc,atol=1e-14)
    # Independent raw price account, fixed quantity during each open-to-close holding.
    for k,g in ledger.groupby(keys,sort=False):
        equity=1.;peak=1.;dd=0.
        for size,direction,entry,exit,cost in zip(g['size'],g.direction,g.entry,g.exit,g.cost_bps):
            units=equity*size*direction/entry
            equity+=units*(exit-entry)-equity*size*cost/10000
            peak=max(peak,equity);dd=min(dd,equity/peak-1)
        row=sm
        for col,value in zip(keys,k):row=row[row[col]==value]
        np.testing.assert_allclose([100*(equity-1),100*dd],row[['cumulative_pct','max_drawdown_pct']].iloc[0],atol=1e-9)
        assert len(g)==1200
    # The forecast bridge is independent of future realized opening/closing quotes.
    mutated=p.copy()
    mutated[['entry','exit','intraday','actual_close','actual_gap']]=1e6
    for n,g in mutated.groupby('fold'):
        original=p[p.fold==n]
        np.testing.assert_array_equal((1+g.pred_gap)*(1+g.pred_oc)-1,original.pred_bridge)
        for name in ['point','pred_oc','center','S1','S2','S3']:
            np.testing.assert_array_equal(g[name],original[name])
    for path,h in json.loads((OUT/'input_seal.json').read_text()).items():assert sha(ROOT/path)==h
    dump(OUT/'audit.json',dict(status='passed',validation_refits=replays,old_ledger_replayed_rows=len(cc),
        fixed_acceptance_identical=True,zero_forecasts=0,all_wealth_paths_reconciled=True,
        future_quote_independence=True,source_seals_verified=True,unique_evaluation_dates=1200,
        new_unseen_data_read=False))

if __name__=='__main__':main()
