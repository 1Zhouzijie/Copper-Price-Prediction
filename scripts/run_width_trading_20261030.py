"""Frozen historical four-arm trading experiment. No new market data."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT/'configs/width_trading_20261030.json'
C = json.loads(CFG_PATH.read_text())
SRC, OUT = ROOT/C['source'], ROOT/C['output']

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
        default=lambda v: v.tolist() if isinstance(v,np.ndarray) else v.item())+'\n',encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fit_ridge(x,y,t,v,destination):
    mu,sd=x[t].mean(0),np.maximum(x[t].std(0),1e-6)
    z=(x-mu)/sd
    models=[Ridge(alpha=alpha,solver='cholesky').fit(z[t],y[t]) for alpha in C['ridge_alphas']]
    scores=[np.mean((m.predict(z[v])-y[v])**2) for m in models]
    best=int(np.argmin(scores));m=models[best];p=m.predict(z)
    state=dict(mean=mu,std=sd,coef=m.coef_,intercept=m.intercept_,
               alpha=C['ridge_alphas'][best],validation_mse=scores[best])
    dump(destination.with_suffix('.json'),state)
    pd.DataFrame(dict(alpha=C['ridge_alphas'],mse=scores)).to_csv(destination.with_suffix('.csv'),index=False)
    s=json.loads(destination.with_suffix('.json').read_text())
    np.testing.assert_allclose(p,s['intercept']+((x-s['mean'])/s['std'])@s['coef'],atol=1e-14)
    return p

def hashes(dates,salt='tie'):
    return np.array([int(hashlib.sha256((salt+str(d)).encode()).hexdigest()[:13],16)/16**13 for d in dates])

def threshold(score,eligible,budget):
    a=score[eligible]
    assert len(a)
    cut=float(np.quantile(a,budget,method='inverted_cdf'))
    frac=float(np.clip((budget*len(a)-np.sum(a<cut))/np.sum(a==cut),0,1))
    return cut,frac

def accept(score,eligible,cut,frac,h):
    return eligible & ((score<cut)|((score==cut)&(h<frac)))

def main():
    if OUT.exists():
        raise RuntimeError('Output exists; preserve completed run.')
    OUT.mkdir(parents=True)
    paths=[CFG_PATH,Path(__file__),ROOT/'reports/WIDTH_TRADING_PROTOCOL_20261030.md',
           SRC/'data.npz',SRC/'protocol.json',SRC/'raw_prefix.csv']
    paths += list(SRC.glob('fold*/ridge.json'))+list(SRC.glob('fold*/seed*/base_predictions.npz'))
    for f in range(1,7):
        paths.append(ROOT/f'outputs/experiments/interval_model_benchmark_20261028/fold{f:02}/width/Ridge/seed-1.joblib')
    dump(OUT/'input_seal.json',{p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    oldseal=json.loads((SRC/'preflight_seal.json').read_text())
    for name in ['data.npz','protocol.json','raw_prefix.csv']:
        assert sha(SRC/name)==oldseal[(SRC/name).relative_to(ROOT).as_posix()]
    trained=json.loads((SRC/'training_seal.json').read_text())
    for p in paths:
        if p.name in ['ridge.json','base_predictions.npz']:
            assert sha(p)==trained[p.relative_to(SRC).as_posix()]
    a=dict(np.load(SRC/'data.npz'))
    proto=json.loads((SRC/'protocol.json').read_text())
    raw=pd.read_csv(SRC/'raw_prefix.csv').set_index('date')
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    assert raw.index[-1]=='2025-11-18'
    prices=raw.loc[a['target_dates']]
    assert (prices.low<=prices[['open','close']].min(axis=1)).all()
    assert (prices.high>=prices[['open','close']].max(axis=1)).all()
    assert (prices[['open','high','low','close']]>0).all().all()
    assert (raw.index.get_indexer(a['target_dates'])==raw.index.get_indexer(a['dates'])+1).all()
    close=raw.loc[a['dates'],'close'].to_numpy()
    yc=prices.close.to_numpy()/close-1
    ym=(prices.high.to_numpy()+prices.low.to_numpy())/(2*close)-1
    yh=(prices.high.to_numpy()-prices.low.to_numpy())/(2*close)
    np.testing.assert_allclose(a['y'].mean(1),ym,atol=1e-8)
    np.testing.assert_allclose((a['y'][:,1]-a['y'][:,0])/2,yh,atol=1e-8)
    # Same arithmetic denominator as the existing range input, now float64 from raw.
    historical_h=((raw.high-raw.low)/(2*raw.close.shift(1))).loc[a['dates']]
    full_h=(raw.high-raw.low)/(2*raw.close.shift(1))
    mean20=full_h.rolling(20).mean().loc[a['dates']].to_numpy()
    np.testing.assert_allclose(mean20,a['x'][:,5].mean(1)/2,atol=1e-8)
    x=a['x'][:,C['common_channels'],:].astype(float).reshape(len(yc),-1)
    sig=raw.close.pct_change().rolling(20).std(ddof=1).loc[a['dates']].to_numpy()
    q=np.minimum(C['risk_cap'],C['risk_daily_target']/np.maximum(sig,1e-4))
    master=[];checkrows=[]
    import joblib
    previous=pd.read_csv(ROOT/'outputs/experiments/interval_model_benchmark_20261028/comparison_predictions.csv')
    for fold in proto['folds']:
        n=fold['fold'];f={k:np.arange(*v) for k,v in fold['indices'].items()}
        for left,right in [('T','V'),('V','Cval'),('Cval','E')]:
            assert a['target_dates'][f[left][-1]] < a['dates'][f[right][0]]
        fd=OUT/f'fold{n:02}';fd.mkdir()
        p=fit_ridge(x,yc,f['T'],f['V'],fd/'close')
        m=fit_ridge(x,ym,f['T'],f['V'],fd/'center')
        r=json.loads((SRC/f'fold{n:02}/ridge.json').read_text())
        ridge=np.maximum(r['intercept']+((a['x'][:,5].astype(float)-r['mean'])/r['std'])@r['coef'],1e-6)
        preds=[dict(np.load(SRC/f'fold{n:02}/seed{seed}/base_predictions.npz')) for seed in C['seeds']]
        widths=np.array([(s['width_mse'][:,1]-s['width_mse'][:,0])/2 for s in preds])
        cnn=widths.mean(0)
        endpoint=np.mean([(s['endpoint_mae'][:,1]-s['endpoint_mae'][:,0])/2 for s in preds],axis=0)
        cnncenter=np.mean([s['endpoint_mae'].mean(1) for s in preds],axis=0)
        for model,pred in [('CNN',cnn),('Ridge_original_grid',ridge)]:
            saved=previous[(previous.fold==n)&(previous.target=='width')&(previous.model==model)&(previous.stage=='E')]
            expected=saved.groupby('index').predicted.mean().reindex(f['E']).to_numpy()
            np.testing.assert_allclose(pred[f['E']],expected,atol=2e-7,rtol=1e-5)
        rg=joblib.load(ROOT/f'outputs/experiments/interval_model_benchmark_20261028/fold{n:02}/width/Ridge/seed-1.joblib')
        ridge7=np.maximum(rg['model'].predict((a['x'][:,5].astype(float)-rg['mean'])/rg['std'])*rg['ystd']+rg['ymean'],1e-6)
        xm=np.stack([a['x'][:,5,-1],a['x'][:,5,-5:].mean(1),a['x'][:,5].mean(1)],axis=1).astype(float)
        multiscale=np.maximum(fit_ridge(xm,yh,f['T'],f['V'],fd/'multiscale'),1e-6)
        extreme=float(np.quantile(yh[f['T']],.9))
        ix=np.concatenate([f['Cval'],f['E']])
        frame=pd.DataFrame(dict(fold=n,index=ix,stage=['C']*len(f['Cval'])+['E']*len(f['E']),
            date=a['dates'][ix],target_date=a['target_dates'][ix],point=p[ix],center=m[ix],
            center_cnn=cnncenter[ix],direction=np.sign(p[ix]),S1=mean20[ix],S2=ridge[ix],S3=cnn[ix],
            S0=np.ones(len(ix)),constant=np.repeat(yh[f['T']].mean(),len(ix)),
            lag1=historical_h.to_numpy()[ix],multiscale=multiscale[ix],ridge7=ridge7[ix],endpoint=endpoint[ix],
            actual_close=yc[ix],actual_center=ym[ix],actual_half=yh[ix],
            entry=prices.open.to_numpy()[ix],exit=prices.close.to_numpy()[ix],
            intraday=(prices.close.to_numpy()/prices.open.to_numpy()-1)[ix],
            sigma=sig[ix],risk_q=q[ix],extreme=yh[ix]>extreme,
            known_extreme=historical_h.to_numpy()[ix]>extreme,extreme_threshold=extreme))
        for j,seed in enumerate(C['seeds']):frame[f'cnn_seed{seed}']=widths[j,ix]
        assert np.isfinite(frame.select_dtypes('number')).all().all()
        master.append(frame)
        checkrows.append(dict(fold=n,last_fit_label=a['target_dates'][f['T'][-1]],
            last_select_label=a['target_dates'][f['V'][-1]],last_cal_label=a['target_dates'][f['Cval'][-1]],
            first_trade=a['target_dates'][f['E'][0]],evaluation_n=len(f['E'])))
        print('PREDICTIONS fold',n,flush=True)
    panel=pd.concat(master,ignore_index=True)
    panel.to_csv(OUT/'prediction_panel.csv',index=False)
    dump(OUT/'date_usage_registry.json',dict(status=C['evaluation_status'],folds=checkrows,
        data_cutoff=raw.index[-1],new_unseen_data_read=False))
    # Save all forecasts before opening the return comparison.
    dump(OUT/'prediction_seal.json',{'prediction_panel.csv':sha(OUT/'prediction_panel.csv')})
    evaluate(panel)

def evaluate(panel):
    rows=[];cuts=[];deg=[];scaling_checks=0
    widthnames=['S1','S2','S3','constant','lag1','multiscale','ridge7','endpoint']+[f'cnn_seed{s}' for s in C['seeds']]
    for centername in ['center','center_cnn']:
        for n,frame in panel.groupby('fold',sort=True):
            frame=frame.reset_index(drop=True)
            cal=(frame.stage=='C').to_numpy();ev=~cal
            eligible=(frame.direction!=0).to_numpy()
            dist=abs(frame.point-frame[centername]).to_numpy()
            h=hashes(frame.date)
            for budget in [None]+C['budgets']:
                tag='A' if budget is None else f'B{int(100*budget)}'
                acts={'S0':eligible}
                for model in widthnames+(['signal'] if budget is not None else []):
                    score=-abs(frame.point).to_numpy() if model=='signal' else dist/np.maximum(frame[model].to_numpy(),1e-6)
                    if budget is None:
                        action=eligible&(score<=1);cut=1.;frac=1.
                    else:
                        cut,frac=threshold(score[cal],eligible[cal],budget)
                        action=accept(score,eligible,cut,frac,h)
                        if model!='signal':
                            # Power of two scaling preserves floating-point ties exactly.
                            c2,f2=threshold(score[cal]/2,eligible[cal],budget)
                            assert np.array_equal(action,accept(score/2,eligible,c2,f2,h))
                            scaling_checks+=1
                    acts[model]=action
                    cuts.append(dict(center=centername,fold=n,panel=tag,model=model,threshold=cut,tie_fraction=frac,
                        cal_participation=action[cal].mean(),eval_participation=action[ev].mean(),
                        eval_ties=int((score[ev]==cut).sum()),cal_score_p50=float(np.median(score[cal])),
                        cal_score_p95=float(np.quantile(score[cal],.95))))
                for model in ['S1','S2','S3']:
                    acts['scaled_'+model]=eligible*acts[model][cal].sum()/eligible[cal].sum()
                for model,act in acts.items():
                    for risk in [False,True]:
                        size=act.astype(float)*(frame.risk_q.to_numpy() if risk else 1.)
                        # Primary economic ledger: unit notional on each daily equity.
                        for cost in C['costs_bps']:
                            g=frame[ev].copy()
                            g['center_variant']=centername;g['panel']=tag;g['model']=model
                            g['risk_scaled']=risk;g['cost_bps']=cost;g['size']=size[ev]
                            g['gross']=g['size']*g.direction*g.intraday
                            g['fee']=g['size']*cost/10000
                            g['net']=g.gross-g.fee
                            rows.append(g)
                if budget is not None:
                    for model in ['S1','S2','S3']:
                        weight=frame.risk_q.to_numpy()*frame.sigma.to_numpy()
                        factor=float(np.sum(acts[model][cal]*weight[cal])/np.sum(eligible[cal]*weight[cal]))
                        g=frame[ev].copy()
                        g['center_variant']=centername;g['panel']=tag;g['model']='riskmatch_'+model
                        g['risk_scaled']=True;g['cost_bps']=5
                        g['size']=eligible[ev]*frame.risk_q.to_numpy()[ev]*factor
                        g['gross']=g['size']*g.direction*g.intraday;g['fee']=g['size']*.0005
                        g['net']=g.gross-g.fee;rows.append(g)
    ledger=pd.concat(rows,ignore_index=True)
    # Avoid duplicating forecast columns in the full ledger.
    keys=['center_variant','panel','model','risk_scaled','cost_bps']
    keep=keys+['fold','index','date','target_date','direction','entry','exit','sigma','extreme','known_extreme',
               'size','gross','fee','net']
    ledger=ledger[keep]
    ledger.to_csv(OUT/'daily_ledger.csv.gz',index=False,compression='gzip')
    pd.DataFrame(cuts).to_csv(OUT/'thresholds.csv',index=False)
    summary=[]
    for k,g in ledger.groupby(keys,sort=False):
        summary.append(dict(zip(keys,k),**metrics(g)))
    sm=pd.DataFrame(summary);sm.to_csv(OUT/'summary.csv',index=False)
    main=ledger[(ledger.center_variant=='center')&(~ledger.risk_scaled)&(ledger.cost_bps==5)&
                (ledger.model.isin(['S0','S1','S2','S3','constant','signal','scaled_S1','scaled_S2','scaled_S3']))]
    sub=[]
    for k,g in main.groupby(['panel','model'],sort=False):
        for n in range(1,7):
            sub.append(dict(panel=k[0],model=k[1],group=f'fold{n}',**metrics(g[g.fold==n])))
            sub.append(dict(panel=k[0],model=k[1],group=f'exclude_fold{n}',**metrics(g[g.fold!=n])))
        for name,mask in [('last_two',g.fold>=5),('extreme',g.extreme),('ordinary',~g.extreme),
                          ('known_extreme',g.known_extreme),('known_normal',~g.known_extreme),
                          ('onset',g.extreme&~g.known_extreme),('persistent',g.extreme&g.known_extreme)]:
            sub.append(dict(panel=k[0],model=k[1],group=name,**metrics(g[mask])))
        top=g.nlargest(5,'net').index
        sub.append(dict(panel=k[0],model=k[1],group='remove_top5',**metrics(g.drop(top))))
    pd.DataFrame(sub).to_csv(OUT/'subperiods.csv',index=False)
    b=main[main.panel=='B50'].pivot(index='index',columns='model',values='net').sort_index()
    e=panel[panel.stage=='E'].sort_values('index').reset_index(drop=True)
    assert len(e)==1200 and e['index'].is_unique
    random_mean=.5*(e.direction.to_numpy()*e.intraday.to_numpy()-.0005)
    b['random_expected']=random_mean
    comparisons=[('S3','S2'),('S2','S1'),('S3','signal'),('S3','constant'),
                 ('S2','constant'),('S3','random_expected'),('S2','random_expected')]
    delta=np.stack([(b[u]-b[v]).to_numpy() for u,v in comparisons],axis=1)
    intervals=[]
    for length in C['bootstrap_blocks']:
        rng=np.random.default_rng(C['random_seed']);samples=[]
        for _ in range(C['bootstrap_repetitions']):
            ix=np.empty(len(e),dtype=int);ix[0]=rng.integers(len(e))
            restarts=rng.random(len(e))<1/length;starts=rng.integers(len(e),size=len(e))
            for j in range(1,len(e)):ix[j]=starts[j] if restarts[j] else (ix[j-1]+1)%len(e)
            samples.append(delta[ix].mean(0))
        draws=np.array(samples);mu=delta.mean(0)
        low,high=np.quantile(draws,[.025,.975],axis=0)
        pv=(1+np.sum(abs(draws-mu)>=abs(mu),axis=0))/(len(draws)+1)
        adj=holm(pv);mainadj=holm(pv[:3])
        for j,(u,v) in enumerate(comparisons):
            intervals.append(dict(model=u,baseline=v,block=length,daily_difference_bps=mu[j]*10000,
                ci_low_bps=low[j]*10000,ci_high_bps=high[j]*10000,p=pv[j],
                holm_primary=mainadj[j] if j<3 else np.nan,holm_all=adj[j]))
    pd.DataFrame(intervals).to_csv(OUT/'statistical_tests.csv',index=False)
    random_rows=[]
    rng=np.random.default_rng(C['random_seed'])
    for budget in C['budgets']:
        for path in range(C['random_paths']):
            size=(rng.random(len(e))<budget)*(e.direction.to_numpy()!=0)
            net=size*(e.direction.to_numpy()*e.intraday.to_numpy()-.0005)
            random_rows.append(dict(budget=budget,path=path,participation=size.mean(),
                mean_net_bps=net.mean()*10000,cumulative_pct=100*(np.prod(1+net)-1)))
    pd.DataFrame(random_rows).to_csv(OUT/'random_paths.csv',index=False)
    at=[]
    bmain=main[main.panel=='B50']
    for u,v in comparisons[:5]:
        ug=bmain[bmain.model==u].set_index('index').sort_index()
        vg=bmain[bmain.model==v].set_index('index').sort_index()
        for label,mask in [('both', (ug['size']>0)&(vg['size']>0)),
                           ('first_only',(ug['size']>0)&(vg['size']==0)),
                           ('second_only',(ug['size']==0)&(vg['size']>0)),
                           ('neither',(ug['size']==0)&(vg['size']==0))]:
            at.append(dict(model=u,baseline=v,group=label,n=int(mask.sum()),
                gross_contribution_bps=(ug.gross-vg.gross)[mask].sum()/1200*10000,
                cost_contribution_bps=-(ug.fee-vg.fee)[mask].sum()/1200*10000,
                net_contribution_bps=(ug.net-vg.net)[mask].sum()/1200*10000))
    pd.DataFrame(at).to_csv(OUT/'attribution.csv',index=False)
    # Post-hoc mechanism diagnostic: circular 20-date block shifts within each E fold.
    mismatch=[]
    for model in ['S1','S2','S3']:
        for shift in range(1,10):
            gains=[];counts=[]
            for n,g in e.groupby('fold'):
                cut=pd.DataFrame(cuts).query("center=='center' and panel=='B50' and model==@model and fold==@n").iloc[0]
                score=abs(g.point-g.center).to_numpy()/np.roll(g[model].to_numpy(),20*shift)
                action=accept(score,(g.direction!=0).to_numpy(),cut.threshold,cut.tie_fraction,hashes(g.date))
                gains.extend(action*(g.direction*g.intraday-.0005));counts.extend(action)
            mismatch.append(dict(model=model,shift_blocks=shift,mean_net_bps=np.mean(gains)*10000,
                                 participation=np.mean(counts)))
    pd.DataFrame(mismatch).to_csv(OUT/'block_mismatch.csv',index=False)
    prediction_rows=[]
    for name,target in [('point','actual_close'),('center','actual_center'),('S1','actual_half'),('S2','actual_half'),('S3','actual_half')]:
        prediction_rows.append(dict(model=name,mae_pp=100*np.mean(abs(e[name]-e[target])),
            corr=e[name].corr(e[target]),mse=np.mean((e[name]-e[target])**2)))
    pd.DataFrame(prediction_rows).to_csv(OUT/'prediction_metrics.csv',index=False)
    audit(panel,ledger,sm,scaling_checks)
    print(sm[(sm.center_variant=='center')&(~sm.risk_scaled)&(sm.cost_bps==5)&
             sm.panel.isin(['A','B50'])&sm.model.isin(['S0','S1','S2','S3','constant','signal'])].to_string(index=False),flush=True)

def metrics(g):
    if not len(g):return dict(n=0)
    r=g.net.to_numpy();equity=np.r_[1,np.cumprod(1+r)]
    draw=equity/np.maximum.accumulate(equity)-1
    sd=np.std(r,ddof=1) if len(r)>1 else np.nan
    n=len(r);a=r-r.mean()
    lrv=np.dot(a,a)/n
    for lag in range(1,min(20,n-1)+1):
        lrv+=2*(1-lag/21)*np.dot(a[lag:],a[:-lag])/n
    return dict(n=n,trades=int((g['size']>0).sum()),participation=float((g['size']>0).mean()),
        exposure=g['size'].mean(),risk_exposure=(g['size']*g.sigma).mean(),
        long_share=float(((g['size']>0)&(g.direction>0)).sum()/max((g['size']>0).sum(),1)),
        one_way_fills=2*int((g['size']>0).sum()),turnover=2*g['size'].mean(),
        mean_net_bps=r.mean()*10000,cumulative_pct=100*(equity[-1]-1),
        annualized_pct=100*(equity[-1]**(252/n)-1),max_drawdown_pct=100*draw.min(),
        sharpe=np.sqrt(252)*r.mean()/sd if sd>0 else np.nan,
        sharpe_hac20=np.sqrt(252)*r.mean()/np.sqrt(lrv) if lrv>0 else np.nan,
        break_even_bps=10000*g.gross.sum()/g['size'].sum() if g['size'].sum()>0 else np.nan,
        worst_day_pct=100*r.min(),tail5_mean_pct=100*r[r<=np.quantile(r,.05)].mean(),
        mean_per_trade_bps=10000*r.sum()/max((g['size']>0).sum(),1))

def holm(p):
    order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def audit(panel,ledger,sm,scale_checks):
    # Different arithmetic route: signed units * price difference, then equity recursion.
    np.testing.assert_allclose(ledger.net,
        ledger['size']*ledger.direction/ledger.entry*(ledger.exit-ledger.entry)-ledger['size']*ledger.cost_bps/10000,
        rtol=1e-10,atol=1e-14)
    assert not ledger.duplicated(['center_variant','panel','model','risk_scaled','cost_bps','index']).any()
    keys=['center_variant','panel','model','risk_scaled','cost_bps']
    for k,g in ledger.groupby(keys,sort=False):
        val=1.;peak=1.;dd=0.
        for r in g.net:
            val*=1+r;peak=max(peak,val);dd=min(dd,val/peak-1)
        s=sm
        for col,value in zip(keys,k):s=s[s[col]==value]
        np.testing.assert_allclose([100*(val-1),100*dd],
            s[['cumulative_pct','max_drawdown_pct']].iloc[0],atol=1e-9)
        assert len(g)==1200
    # Outcome mutation check: calculation of decisions uses only sealed forecasts/calibration.
    cases=0
    for _,g in panel.groupby('fold'):
        for model in ['S1','S2','S3']:
            cal=(g.stage=='C').to_numpy();eligible=(g.direction!=0).to_numpy()
            z=abs(g.point-g.center).to_numpy()/g[model].to_numpy()
            cut,frac=threshold(z[cal],eligible[cal],.5)
            before=accept(z,eligible,cut,frac,hashes(g.date))
            mutated=g.copy()
            mutated.loc[~cal,['actual_close','actual_center','actual_half','entry','exit','intraday']]=1e6
            z2=abs(mutated.point-mutated.center).to_numpy()/mutated[model].to_numpy()
            c2,f2=threshold(z2[cal],eligible[cal],.5)
            assert np.array_equal(before,accept(z2,eligible,c2,f2,hashes(mutated.date)));cases+=1
    for p,h in json.loads((OUT/'input_seal.json').read_text()).items():assert sha(ROOT/p)==h
    dump(OUT/'independent_audit.json',dict(status='passed',all_ledger_pnl_recomputed=True,
        all_equity_paths_recomputed=True,old_prediction_replay=True,new_ridge_reload=True,
        chronology_and_ohlc=True,evaluation_days=1200,scaling_invariance_cases=scale_checks,
        outcome_mutation_cases=cases,rows=len(ledger),
        execution_scope='OHLC conditional scenario; contract mapping and tradability not certified'))

if __name__=='__main__':main()
