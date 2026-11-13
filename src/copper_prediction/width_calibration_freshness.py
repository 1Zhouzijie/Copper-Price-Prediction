"""Causal calibration-window diagnostics, independent of neural training."""
import numpy as np

TAUS=np.array([.5,.8,.9])


def mature_window(target_dates, origin, window=252):
    stop=int(np.searchsorted(target_dates,origin,side='left'))
    if stop<window:
        raise ValueError('Insufficient strictly mature labels')
    return np.arange(stop-window,stop)


def multiplier(y,s,idx):
    values=np.asarray(y)[idx]/np.asarray(s)[idx]
    weights=np.asarray(s)[idx]
    if not np.all(np.isfinite(values)) or not np.all(weights>0):
        raise ValueError('Finite ratios and positive scales required')
    order=np.argsort(values,kind='stable')
    cumulative=np.cumsum(weights[order])
    return values[order[np.minimum(np.searchsorted(cumulative,TAUS*cumulative[-1],side='left'),len(idx)-1)]]


def forecast(y,s,origins,target_dates,e_idx,old_idx,rule,window=252):
    frozen=old_idx if rule=='F' else mature_window(target_dates,origins[e_idx[0]],window)
    if rule not in ('F','R','U'):
        raise ValueError(rule)
    predictions=[];multipliers=[];windows=[]
    for i in e_idx:
        idx=mature_window(target_dates,origins[i],window) if rule=='U' else frozen
        if target_dates[idx[-1]]>=origins[i]:
            raise ValueError('Immature calibration label')
        k=multiplier(y,s,idx)
        predictions.append(s[i]*k);multipliers.append(k);windows.append([idx[0],idx[-1]+1])
    return np.array(predictions),np.array(multipliers),np.array(windows)
