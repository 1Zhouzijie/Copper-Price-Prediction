"""Historical attribution of the fixed-gate B25 OC experiments."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/experiments/direction_alignment_20261030"
OUT = ROOT / "outputs/experiments/b25_trade_selection_20261108"
MODELS = ["S1", "constant", "S2", "S3"]
SEED = 20261108
COST = 0.0005


def cumulative(r):
    return 100 * np.expm1(np.log1p(r).sum(axis=-1))


def inputs():
    sealed = json.loads((SOURCE / "delivery_seal.json").read_text())["files"]
    for filename in ["prediction_panel.csv", "daily_ledger.csv.gz", "summary.csv", "thresholds.csv"]:
        path = SOURCE / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sealed[path.relative_to(ROOT).as_posix()]
    predictions = pd.read_csv(SOURCE / "prediction_panel.csv").query("stage == 'E'").sort_values("index")
    dates = predictions.set_index("index")
    ledger = pd.read_csv(SOURCE / "daily_ledger.csv.gz")
    main = ledger.query("gate == 'fixed' and direction_model == 'OC' and panel == 'B25' and cost_bps == 5")
    masks = main.pivot(index="index", columns="strategy", values="size").reindex(dates.index)
    assert len(dates) == 1200 and dates.target_date.is_unique and dates.target_date.is_monotonic_increasing
    assert dates.groupby("fold").size().eq(200).all() and masks.notna().all().all()
    gross = np.sign(dates.pred_oc) * (dates.exit / dates.entry - 1)
    y = gross - COST
    assert masks.S0.eq(1).all() and masks[MODELS].isin([0, 1]).all().all()
    thresholds = pd.read_csv(SOURCE / "thresholds.csv").query("gate == 'fixed' and direction_model == 'OC' and panel == 'B25'")
    published = pd.read_csv(SOURCE / "summary.csv").query("gate == 'fixed' and direction_model == 'OC' and panel == 'B25' and cost_bps == 5").set_index("strategy")
    for model in ["S0", *MODELS]:
        old = main[main.strategy.eq(model)].set_index("index").loc[dates.index]
        calculated = masks[model] * y
        np.testing.assert_allclose(calculated, old.net, atol=1e-14)
        np.testing.assert_allclose(cumulative(calculated.to_numpy()), published.loc[model, "cumulative_pct"], atol=1e-9)
        if model in MODELS:
            cut = dates.fold.map(thresholds[thresholds.strategy.eq(model)].set_index("fold").threshold)
            score = abs(dates.point - dates.center) / dates[model]
            assert (score != cut).all()
            np.testing.assert_array_equal(score <= cut, masks[model].astype(bool))
    return dates, masks, gross, y


def describe(size, unit_net):
    returns = size * unit_net
    return dict(n=len(size), trades=int((size > 0).sum()), exposure_pct=100 * size.mean(),
                cumulative_pct=cumulative(returns.to_numpy()), mean_net_bp=10000 * returns.mean(),
                mean_gross_bp=10000 * (size * (unit_net + COST)).mean(),
                mean_cost_bp=10000 * COST * size.mean(), trade_win_pct=100 * (returns[size > 0] > 0).mean())


def deterministic(dates, masks, y):
    sizes = masks[["S0", *MODELS]].copy()
    sizes["quarter"] = 0.25
    assert np.isfinite(dates.sigma).all() and (dates.sigma > 0).all()
    for model in MODELS:
        sizes[f"matched_{model}"] = sizes[model].groupby(dates.fold).transform("mean")
        sizes[f"side_matched_{model}"] = sizes[model].groupby([dates.fold, np.sign(dates.pred_oc)]).transform("mean")
        risk = (sizes[model] * dates.sigma).groupby(dates.fold).transform("sum")
        sizes[f"risk_matched_{model}"] = risk / dates.sigma.groupby(dates.fold).transform("sum")
        np.testing.assert_allclose((sizes[f"risk_matched_{model}"] * dates.sigma).groupby(dates.fold).sum(),
                                   (sizes[model] * dates.sigma).groupby(dates.fold).sum())
    periods = [(0, dates.index), *dates.groupby("fold").groups.items()]
    rows, decompositions, pairs, influence = [], [], [], []
    for fold, index in periods:
        unit = y.loc[index]
        for model in sizes:
            size = sizes.loc[index, model]
            rows.append(dict(fold=fold, start=dates.loc[index, "target_date"].iloc[0],
                             end=dates.loc[index, "target_date"].iloc[-1], model=model, **describe(size, unit)))
        for model in MODELS:
            s = sizes.loc[index, model]
            p = sizes.loc[index, f"matched_{model}"]
            side = sizes.loc[index, f"side_matched_{model}"]
            scale = ((p - 1) * unit).mean() * 10000
            timing = ((s - p) * unit).mean() * 10000
            total = ((s - 1) * unit).mean() * 10000
            np.testing.assert_allclose(scale + timing, total, atol=1e-12)
            decompositions.append(dict(fold=fold, model=model, vs_full_bp=total, scale_bp=scale,
                    selection_bp=timing, side_mix_bp=((side-p)*unit).mean()*10000,
                    within_side_selection_bp=((s-side)*unit).mean()*10000))
        for model, ref in [("S2","S1"),("S3","S1"),("S2","constant"),("S3","constant"),("S3","S2")]:
            a, b = sizes.loc[index,model], sizes.loc[index,ref]
            only_a, only_b = (a > b), (b > a)
            pos = unit[only_a].sum()/len(unit)*10000
            neg = -unit[only_b].sum()/len(unit)*10000
            pairs.append(dict(fold=fold, model=model, reference=ref, both=int(((a+b)==2).sum()),
                    only_model=int(only_a.sum()),only_ref=int(only_b.sum()),model_only_bp=pos,
                    missed_ref_bp=neg,delta_bp=pos+neg))
            np.testing.assert_allclose(pos+neg, ((a-b)*unit).mean()*10000, atol=1e-12)
    summary=pd.DataFrame(rows)
    for model in MODELS:
        r=sizes[model]*y
        for fold in range(1,7):
            influence.append(dict(model=model, removed=f"fold{fold}", remaining_cumulative_pct=cumulative(r[dates.fold.ne(fold)].to_numpy())))
        for n in [1,3]:
            ids=r.nlargest(n).index
            influence.append(dict(model=model, removed=f"top{n}", remaining_cumulative_pct=cumulative(r.drop(ids).to_numpy()),
                                  removed_trade_dates="|".join(dates.loc[ids,"target_date"])))
        per=summary.query("model == @model and fold != 0")
        np.testing.assert_allclose(100*(np.prod(1+per.cumulative_pct/100)-1),cumulative(r.to_numpy()),atol=1e-9)
    summary.to_csv(OUT/"periods.csv",index=False)
    pd.DataFrame(decompositions).to_csv(OUT/"decomposition.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"disagreements.csv",index=False)
    pd.DataFrame(influence).to_csv(OUT/"influence.csv",index=False)
    daily=dates[["fold","date","target_date","point","center","S1","S2","S3","constant","pred_oc","entry","exit","sigma"]].copy()
    daily["full_net"]=y
    for name in sizes:
        daily["size_"+name]=sizes[name]
        daily["net_"+name]=y*sizes[name]
    daily.to_csv(OUT/"daily_attribution.csv",index=True)
    return sizes


def random_reference(dates, sizes, y):
    """Common RNG draws across controls. One randomized path runs across all six folds."""
    rng=np.random.default_rng(SEED)
    paths=10000
    keys=["random25",*[f"random_matched_{m}" for m in MODELS]]
    log_returns={k:np.empty((paths,6)) for k in keys}
    net_sums={k:np.empty((paths,6)) for k in keys}
    for fold,index in dates.groupby("fold").groups.items():
        unit=y.loc[index].to_numpy()
        side=np.sign(dates.loc[index,"pred_oc"].to_numpy())
        for start in range(0,paths,250):
            span=slice(start,start+250)
            ranks=rng.random((250,len(unit)))
            masks={"random25":ranks<0.25}
            for m in MODELS:
                mask=np.zeros_like(ranks,dtype=bool)
                for direction in [-1,1]:
                    columns=np.flatnonzero(side==direction)
                    k=int(sizes.loc[index,m].to_numpy()[columns].sum())
                    if k:
                        selected=np.argpartition(ranks[:,columns],k-1,axis=1)[:,:k]
                        mask[np.arange(250)[:,None],columns[selected]]=True
                    assert (mask[:,columns].sum(1)==k).all()
                masks[f"random_matched_{m}"]=mask
            for key,mask in masks.items():
                net=mask*unit
                log_returns[key][span,fold-1]=np.log1p(net).sum(1)
                net_sums[key][span,fold-1]=net.sum(1)
    records=[]
    for k in keys:
        for f in range(7):
            idx=dates.index if f==0 else dates.index[dates.fold.eq(f)]
            logr=log_returns[k].sum(1) if f==0 else log_returns[k][:,f-1]
            sums=net_sums[k].sum(1) if f==0 else net_sums[k][:,f-1]
            cr=100*np.expm1(logr)
            m=k.removeprefix("random_matched_")
            expected=sizes.loc[idx,f"side_matched_{m}"] if m in MODELS else 0.25
            np_target=cumulative((sizes.loc[idx,m]*y.loc[idx]).to_numpy()) if m in MODELS else np.nan
            records.append(dict(reference=k,fold=f,paths=paths,median_pct=np.median(cr),lo_pct=np.quantile(cr,.025),
                  hi_pct=np.quantile(cr,.975),expected_mean_net_bp=(expected*y.loc[idx]).mean()*10000,
                  simulated_mean_net_bp=sums.mean()/len(idx)*10000,
                  observed_percentile=100*np.mean(cr<=np_target) if m in MODELS else np.nan))
    pd.DataFrame(records).to_csv(OUT/"random_reference.csv",index=False)


def paired_intervals(dates, sizes, y):
    """Stationary resampling within fold. Refit fold-matched exposure for each draw."""
    rows=[]
    for length in [20,60]:
        rng=np.random.default_rng(SEED)
        cases=[(m,r) for m in ["S2","S3"] for r in ["cash","quarter","matched","constant","S1"]]+[("S3","S2")]
        draws=np.zeros((5000,len(cases)))
        point=np.zeros(len(cases))
        for _,idx in dates.groupby("fold").groups.items():
            n=len(idx);ix=np.empty((5000,n),dtype=np.int32);ix[:,0]=rng.integers(n,size=len(ix))
            for j in range(1,n):
                ix[:,j]=np.where(rng.random(len(ix))<1/length,rng.integers(n,size=len(ix)),(ix[:,j-1]+1)%n)
            unit=y.loc[idx].to_numpy()
            for j,(m,r) in enumerate(cases):
                mask=sizes.loc[idx,m].to_numpy()
                if r=="matched":
                    draws[:,j]+=(mask*unit)[ix].mean(1)-mask[ix].mean(1)*unit[ix].mean(1)
                    point[j]+=(mask*unit).mean()-mask.mean()*unit.mean()
                else:
                    baseline=0 if r=="cash" else sizes.loc[idx,r].to_numpy()
                    delta=(mask-baseline)*unit
                    draws[:,j]+=delta[ix].mean(1)
                    point[j]+=delta.mean()
        draws*=10000/6;point*=10000/6
        for j,(m,r) in enumerate(cases):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            rows.append(dict(model=m,reference=r,block=length,mean_difference_bp=point[j],lo_bp=lo,hi_bp=hi))
    pd.DataFrame(rows).to_csv(OUT/"paired_intervals.csv",index=False)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    dates,masks,gross,y=inputs()
    sizes=deterministic(dates,masks,y)
    random_reference(dates,sizes,y)
    paired_intervals(dates,sizes,y)
    print("1200 dates, six folds. Source hashes, fall-through decisions, daily P&L, cumulative returns, random counts and attribution reconciled.")
