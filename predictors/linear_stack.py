#!/usr/bin/env python3
"""Fork-matched linear stack: causal signal families, ridge, stacking and A2 scores (CPU).

All prediction inputs precede branch sampling. <root>/clean/split.json controls
prompt train/test membership. No test label selects features, penalties or
stack heads. Stages:

  prepare  build fork-matched features for every experiment-10 fork state
           (history, router score, transition, hidden subspace + dynamics,
           router lens, next-token embedding/table, attention, optional draft)
  fit      per layer and horizon: ridge probes and family mixes on TRAIN
           hash>=4 (penalty chosen on hash 2..3, refit on hash>=2), then a
           meta stack on TRAIN hash<2; score TEST against the 8-branch q8
  report   kappa = (B-D)/(B+W), rho, capture, Brier and recall@{1,2,4,8}k with a
           1,000-draw TEST-prompt bootstrap (seed 20261107) -> scores.csv, layers.csv

'stack_all' is the linear row used in the cross-model comparison for the five
chat models. Outputs go to <root>/step/fork11/<model>/.
"""
# from 代码/step_fork_unified_v1.py
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from common import DEFAULT_ROOT, FORK_DIRS as MODELS

NS = (1,2,4,8,16,32,64)
BUDGETS = (1,2,4,8)
SEED = 20261107


def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arrays(path):
    # NpzFile[key] re-reads a whole tensor on every access; keep geometry
    # resident while constructing thousands of independent prefix features.
    with np.load(path) as z:
        return {key:z[key] for key in z.files}


def dense(ids, E):
    y=np.zeros((*ids.shape[:-1],E),np.float32)
    np.put_along_axis(y,ids.astype(int),1,axis=-1)
    return y


def embed(blob, ids):
    return (blob[ids].astype(np.uint32)<<16).view(np.float32)


def unit(x, eps):
    return x/np.sqrt(np.square(x).mean(-1,keepdims=True)+eps)


def prepare(root, model):
    base=root/'fork'/MODELS[model]
    out=root/'step/fork11'/model
    out.mkdir(parents=True,exist_ok=True)
    if (out/'prepared.json').exists():
        return
    prefix=root/'step/fork11/prefix'/model
    pm=json.loads((prefix/'done.json').read_text())
    assert pm['model']==model
    files={r['id']:r for r in pm['files']}
    cfg=json.loads((root/'step/hidden'/model/'geometry.json').read_text())
    geo=load_arrays(root/'step/hidden'/model/'geometry.npz')
    replay=np.load(prefix/'weights.npz')
    W,gamma=replay['W'],replay['gamma']
    np.testing.assert_allclose(geo['Wt'],W*gamma[:,None],atol=1e-7)
    em=json.loads((prefix/'embedding.json').read_text())
    assert sha(prefix/'embedding.bf16')==em['sha256']
    emb=np.memmap(prefix/'embedding.bf16',mode='r',dtype='<u2',shape=tuple(em['shape']))
    manifest=json.loads((base/'manifest.json').read_text())
    # Per-fork sufficient statistics written by measure_ceiling.py (stats.npz); the
    # original pipeline also cross-checked a checksum audit, which is not needed here.
    stats_path=root/'ceiling'/model/'stats.npz'
    if not stats_path.exists():
        stats_path=root/'fork/analysis10'/(model+'.npz')
    stats=np.load(stats_path)
    # Exactly the original experiment-10 row ordering, and exactly its labels.
    prompts=stats['prompts'];pid=stats['pid'];ts=stats['t'];M=len(pid)
    lookup={(str(prompts[p]),int(t)):i for i,(p,t) in enumerate(zip(pid,ts))}
    E,k,L=cfg['E'],cfg['k'],len(cfg['layers'])
    specs={'current':(M,L,E),'raw':(M,L,E),'history':(M,7,L,E),
        'z':(M,L,32),'lens1':(M,L,E),'lens4':(M,L,E),
        'attention':(M,2,L,E),'next_embed':(M,emb.shape[1]),
        'next_table':(M,L,E)}
    if model.startswith('Qwen'):
        specs['draft_embed']=(M,7,emb.shape[1]);specs['draft_table']=(M,7,L,E)
    arrays={n:np.lib.format.open_memmap(out/(n+'.npy'),mode='w+',dtype=np.float32,shape=s) for n,s in specs.items()}
    tablemeta=np.load(root/'step/hidden'/model/'token_table.npz')
    vocab=tablemeta['vocab'];prior=tablemeta['prior'];freq=tablemeta['freq']
    counts=np.load(root/'step/hidden'/model/'token_counts.npy',mmap_mode='r')
    table=(counts+20*prior)/(freq[:,None,None]+20)
    def token_table(ids):
        pos=np.minimum(np.searchsorted(vocab,ids),len(vocab)-1)
        return np.where((vocab[pos]==ids)[...,None,None],table[pos],prior)
    extras={}
    for sh in manifest['fork_extras']['shards']:
        for row in sh['manifest']['files']:
            extras[row['id']]=base/'fork_extras'/sh['shard']/row['file']
    seen=set();current_overlap=[];alignment=[];att_sums=[]
    begin=time.monotonic()
    for sh in manifest['shards']:
        for entry in sh['capture']['files']:
            ident=entry['id'];pfile=prefix/files[ident]['file']
            assert sha(pfile)==files[ident]['sha256']
            with np.load(base/sh['shard']/entry['file']) as z,np.load(extras[ident]) as extra,np.load(pfile) as pre:
                prompt=len(z['prompt_ids']);route=pre['routes']
                assert np.array_equal(pre['tokens'][:prompt],z['prompt_ids'])
                assert np.array_equal(pre['tokens'][prompt:],z['trunk_ids'][:len(pre['tokens'])-prompt])
                history=dense(route,E)
                ph=history[:prompt].mean(0)
                for tstr in entry['branch_lengths']:
                    t=int(tstr);i=lookup[ident,t];end=prompt+t
                    assert i not in seen;seen.add(i)
                    np.testing.assert_array_equal(extra[f'fork_{t}_prefix_ids'],pre['tokens'][:end])
                    h=z[f'fork_{t}_hidden'].astype(np.float32)
                    raw=z[f'fork_{t}_logits'].astype(np.float32)
                    native=select(raw,model,geo['bias'],cfg,k)
                    cur=dense(native,E)
                    arrays['current'][i]=cur;arrays['raw'][i]=raw
                    # Captured h is already RMS-normalized *own* gamma.
                    normalized=h/gamma
                    arrays['z'][i]=np.einsum('lh,lhr->lr',normalized,geo['V'])
                    for name,d in [('lens1',1),('lens4',4)]:
                        src=np.maximum(0,np.arange(L)-d)
                        arrays[name][i]=np.einsum('lh,leh->le',normalized[src],geo['Wt'])
                    current_overlap.append(float((cur*dense(route[end-1],E)).sum()/L/k))
                    alignment.append(float(np.square(np.einsum('lh,leh->le',h,W)-raw).mean()))
                    gen=history[prompt:end].copy();gen[-1]=cur
                    hist=[cur,ph,gen.mean(0)]
                    for tau in (2,8,32,128):
                        decay=np.exp(-1/tau)
                        weights=(1-decay)*decay**np.arange(t-1,-1,-1)
                        hist.append(decay**t*ph+np.einsum('s,sle->le',weights,gen))
                    arrays['history'][i]=np.stack(hist)
                    attention_layers=extra['attention_layers']
                    aggs=[]
                    # Use every true prefix position. Only the last query's
                    # attention was saved; sampled query layers are available at t.
                    for layer in attention_layers:
                        a=extra[f'fork_{t}_layer_{layer}_attention_mean'].astype(np.float32)
                        assert len(a)==end
                        a=a/a.sum();aggs.append(np.einsum('s,sle->le',a,history[:end]))
                    aggs=np.stack(aggs)
                    nearest=np.argmin(abs(np.asarray(attention_layers)[:,None]-np.asarray(cfg['layers'])[None]),axis=0)
                    arrays['attention'][i,0]=aggs[nearest,np.arange(L)]
                    arrays['attention'][i,1]=aggs.mean(0)
                    att_sums.append(float(np.max(abs(aggs.sum(-1)-k))))
                    ids=extra[f'fork_{t}_next50_ids'];prob=extra[f'fork_{t}_next50_probs']
                    assert prob.sum()<=1.00001
                    arrays['next_embed'][i]=unit((embed(emb,ids)*prob[:,None]).sum(0),cfg['norm_eps'])
                    arrays['next_table'][i]=np.einsum('s,sle->le',prob,token_table(ids))+(1-prob.sum())*prior
                    if model.startswith('Qwen'):
                        ids=extra[f'fork_{t}_draft64_ids'][np.asarray(NS)-1]
                        arrays['draft_embed'][i]=unit(embed(emb,ids),cfg['norm_eps'])
                        arrays['draft_table'][i]=token_table(ids)
            if len(seen)//3%100==0:
                print(model,'features',len(seen),M,flush=True)
    assert seen==set(range(M))
    for a in arrays.values():
        assert np.isfinite(a).all();a.flush()
    assignments=json.loads((root/'clean/split.json').read_text())['assignments']
    names=prompts[pid]
    folds=np.array([int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)%10 for s in names])
    train=np.array([assignments[str(s)]=='train' for s in names])
    assert not set(names[train]).intersection(names[~train])
    old=np.load(root/'step/hidden'/model/'index.npz')
    assert all(bool(tr)==(assignments[str(p)]=='train') for p,tr in zip(old['pid'],old['train']))
    valid=stats['valid'][:,1:8]
    assert np.all(stats['counts'][:,1:8].sum(-1)[valid]==8*k)
    # Exact unmodified K=8 counts from experiment 10; no branch is a feature.
    np.save(out/'counts.npy',stats['counts'][:,1:8].astype(np.uint8))
    np.save(out/'within.npy',stats['within'][:,1:8])
    np.save(out/'oracle.npy',stats['recall'][:,1:8])
    np.save(out/'lobo.npy',stats['lobo'][:,1:8])
    np.savez(out/'index.npz',pid=pid,t=ts,prompts=prompts,train=train,fold=folds,valid=stats['valid'][:,1:8])
    dump(out/'prepared.json',dict(model=model,M=M,L=L,E=E,k=k,layers=cfg['layers'],
        fork_manifest_sha256=sha(base/'manifest.json'),fork_checksums_digest=manifest['sha256_of_checksums'],
        exp10_stats_sha256=sha(stats_path),
        prefix_manifest_sha256=sha(prefix/'done.json'),split_sha256=sha(root/'clean/split.json'),
        history='current, prompt, generated prefix mean, EMA2/8/32/128; current from original fork logits',
        attention='five archived last-query weights times independently replayed actual routes at EVERY prompt/trunk position; nearest and five-query-layer mean',
        hidden='stored normalized router input divided by own RMSNorm gamma; V32 and cross-layer W*gamma lenses',
        token='original top50 probability mass plus train-only token table prior for tail/unseen; no realized future IDs',
        draft='Qwen3-0.6B archived causal greedy 64-token IDs; target checkpoint embedding + RMSNorm + physical router',
        prefix_route_overlap_mean=float(np.mean(current_overlap)),prefix_route_overlap_min=float(np.min(current_overlap)),
        hidden_logit_mse=float(np.mean(alignment)),attention_mass_max_error=max(att_sums),
        train_states=int(train.sum()),test_states=int((~train).sum()),seconds=time.monotonic()-begin))


def select(raw,model,bias,cfg,k):
    if model.startswith('Qwen'):
        choice=raw
    else:
        from scipy.special import expit
        choice=expit(raw)+bias
    ng,tg=cfg['n_group'],cfg['topk_group']
    if ng>tg:
        groups=choice.reshape(*choice.shape[:-1],ng,-1)
        gs=np.sort(groups,axis=-1)[...,-2:].sum(-1)
        ix=np.argsort(-gs,axis=-1,kind='stable')[...,:tg]
        mask=np.zeros_like(gs,dtype=bool);np.put_along_axis(mask,ix,True,axis=-1)
        choice=np.where(np.repeat(mask,groups.shape[-1],axis=-1),choice,-1e6)
    return np.argsort(-choice,axis=-1,kind='stable')[...,:k]


def ridge(X,y,fit,val,base,path):
    X=np.asarray(X,np.float64);y=np.asarray(y,np.float64)
    def stats(mask):
        mu=X[mask].mean(0);sd=X[mask].std(0)+1e-3;ym=y[mask].mean(0)
        Z=(X-mu)/sd
        return mu,sd,ym,Z,Z[mask].T@Z[mask],Z[mask].T@(y[mask]-ym)
    mu,sd,ym,Z,g,r=stats(fit)
    grid=(.01,.1,1.)
    losses=[]
    for lam in grid:
        w=np.linalg.solve(g+np.eye(len(g))*lam*fit.sum(),r)
        losses.append(float(np.square(np.clip(Z[val]@w+ym,0,1)-y[val]).mean()))
    lam=grid[int(np.argmin(losses))]
    mu,sd,ym,Z,g,r=stats(base)
    w=np.linalg.solve(g+np.eye(len(g))*lam*base.sum(),r)
    np.savez(path,mean=mu,std=sd,intercept=ym,weights=w,penalty=lam)
    return np.clip(Z@w+ym,0,1).astype(np.float32)


def mix(inputs,y,fit,val,base,path):
    def solve(mask,lam):
        b=y[mask].mean(0)
        X=np.stack([(p[mask]-b).ravel() for p in inputs],axis=1).astype(np.float64)
        r=(y[mask]-b).ravel().astype(np.float64)
        w=np.linalg.solve(X.T@X+np.eye(len(inputs))*(lam*len(r)+1e-8),X.T@r)
        pred=np.broadcast_to(b,y.shape).copy()
        for c,p in zip(w,inputs):
            pred+=np.float32(c)*(p-b)
        return np.clip(pred,0,1),w,b
    grid=(.0001,.001,.01,.1)
    loss=[]
    for lam in grid:
        pred,_,_=solve(fit,lam);loss.append(float(np.square(pred[val]-y[val]).mean()))
    lam=grid[int(np.argmin(loss))];pred,w,b=solve(base,lam)
    np.savez(path,weights=w,intercept=b,penalty=lam)
    return pred.astype(np.float32)


def calibrated(raw,y,fit,val,base,k,model,bias,cfg,path):
    hard=dense(select(raw,model,bias,cfg,k),raw.shape[-1])
    learned=ridge(raw,y,fit,val,base,path.with_name(path.stem+'-probe.npz'))
    return mix([hard,learned],y,fit,val,base,path)


def layer_job(job):
    root,model,j=job
    root=Path(root);o=root/'step/fork11'/model
    out=o/f'J{j}';out.mkdir(exist_ok=True)
    if (out/'scores.npz').exists():
        return model,j
    info=json.loads((o/'prepared.json').read_text());E,k=info['E'],info['k']
    cfg=json.loads((root/'step/hidden'/model/'geometry.json').read_text())
    geo=load_arrays(root/'step/hidden'/model/'geometry.npz');bias=geo['bias'][j]
    ix=np.load(o/'index.npz');train,fold,valid=ix['train'],ix['fold'],ix['valid']
    names=['current','raw','history','z','lens1','lens4','attention','next_embed','next_table','counts','within','oracle','lobo']
    if model.startswith('Qwen'):
        names+=['draft_embed','draft_table']
    data={n:np.load(o/(n+'.npy'),mmap_mode='r') for n in names}
    # Dynamics were fitted only to the original clean TRAIN pool, whose prompt
    # assignments are identical here. It supplies an independently trained A.
    dyn=np.load(root/'step/hidden'/model/'dynamics.npz')
    zall=data['z'].reshape(info['M'],-1)
    global_pc=((zall-dyn['mean'])/dyn['std'])@dyn['global_pc']
    current=data['current'][:,j];source=data['current'][:,max(0,j-1)]
    q1=data['counts'][:,0,j].astype(np.float32)/8
    tm=train&(fold>=2)&valid[:,0]
    T=current[tm].T@q1[tm]+.001;T/=T.sum(-1,keepdims=True)
    C=source[tm].T@q1[tm]+.001;C/=C.sum(-1,keepdims=True)
    np.savez(out/'transition.npz',T=T,C=C)
    vals=[];keys=[];fixtures=[];fixture_rows=[];details=[]
    for ni,N in enumerate(NS):
        begin=time.monotonic();v=valid[:,ni]
        fit=train&(fold>=4)&v;val=train&(fold>=2)&(fold<4)&v;base=train&(fold>=2)&v
        stack=train&(fold<2)&v
        sf=stack&(np.array([int(hashlib.sha256((str(p)+'/meta').encode()).hexdigest()[:8],16)%3 for p in ix['prompts'][ix['pid']]])!=0)
        sv=stack&~sf;test=~train&v
        assert min(fit.sum(),val.sum(),base.sum(),sf.sum(),sv.sum(),test.sum())>0
        y=data['counts'][:,ni,j].astype(np.float32)/8
        def probe(name,X):
            return ridge(X,y,fit,val,base,out/f'N{N}-{name}.npz')
        def family(name,inputs):
            return mix(inputs,y,fit,val,base,out/f'N{N}-{name}.npz')
        predictions={}
        predictions['prior']=np.broadcast_to(y[base].mean(0),y.shape).copy()
        predictions['current']=current.copy()
        history=[data['history'][:,n,j] for n in range(7)]
        # Explicit N-dependent shrinkage in addition to train-selected EMA mix.
        history.append(np.exp(-N/13)*current+(1-np.exp(-N/13))*data['history'][:,1,j])
        predictions['history']=family('history',history)
        predictions['score']=calibrated(data['raw'][:,j],y,fit,val,base,k,model,bias,cfg,out/f'N{N}-score.npz')
        predictions['transition']=family('transition',[
            np.clip(current @ np.linalg.matrix_power(T,N),0,1),
            np.clip(source @ C @ np.linalg.matrix_power(T,N-1),0,1)])
        local=probe('subspace_local',data['z'][:,j])
        joint=probe('subspace_global',np.concatenate([data['z'][:,j],global_pc],axis=-1))
        # Avoid recomputing a large A**N for each target layer.
        dynz=np.load(o/f'dynamics_N{N}.npy',mmap_mode='r')[:,j]
        dyng=dynz@geo['B'][j].T
        dynamic=calibrated(dyng,y,fit,val,base,k,model,bias,cfg,out/f'N{N}-dynamics.npz')
        predictions['dynamics']=dynamic
        predictions['subspace']=family('subspace',[local,joint,dynamic])
        lenses=[probe('lens1',data['lens1'][:,j]),probe('lens4',data['lens4'][:,j])]
        predictions['lens']=family('lens',lenses)
        predictions['hidden']=family('hidden',[predictions['subspace'],predictions['lens']])
        eg=data['next_embed']@geo['Wt'][j].T
        predictions['token_next']=family('token_next',[probe('next_embed',eg),data['next_table'][:,j]])
        at=data['attention'][:,:,j]
        # A convex average may exceed one by one FP32 ulp. This clips only
        # the probability representation, never a variance/A2 statistic.
        predictions['attention_raw']=np.clip(at[:,0],0,1)
        predictions['attention']=family('attention',[at[:,0],probe('attention_nearest',at[:,0]),probe('attention_mean',at[:,1])])
        common=['history','score','transition','hidden','token_next','attention']
        def stacker(name,groupnames):
            return mix([predictions[g] for g in groupnames],y,sf,sv,stack,out/f'N{N}-{name}.npz')
        predictions['stack_history']=stacker('stack_history',common[:3])
        predictions['stack_common']=stacker('stack_common',common)
        full=common.copy()
        if model.startswith('Qwen'):
            dg=data['draft_embed'][:,ni]@geo['Wt'][j].T
            predictions['draft_lens']=calibrated(dg,y,fit,val,base,k,model,bias,cfg,out/f'N{N}-draft_lens.npz')
            predictions['draft']=family('draft',[predictions['draft_lens'],data['draft_table'][:,ni,j]])
            full+=['draft']
        predictions['stack_all']=stacker('stack_all',full)
        # Family contributions refit remaining meta heads on the same train
        # folds. No test-based family/penalty choice is made.
        for group in ('hidden','token_next','attention')+ (('draft',) if model.startswith('Qwen') else ()):
            predictions['drop_'+group]=stacker('drop_'+group,[g for g in full if g!=group])
        for name,p in predictions.items():
            assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1,(model,j,N,name,float(p.min()),float(p.max()))
            qt=y[test];pt=p[test]
            sq=np.square(pt.astype(np.float64)-qt).sum(-1)
            order=np.argsort(-pt,axis=-1,kind='stable')
            recall=np.stack([np.take_along_axis(qt,order[:,:min(b*k,E)],axis=-1).sum(-1)/k for b in BUDGETS],axis=-1)
            assert np.all(recall<=data['oracle'][test,ni,j]+1e-6)
            cl=np.zeros((len(ix['prompts']),6),np.float64)
            np.add.at(cl,ix['pid'][test],np.column_stack([np.ones(test.sum()),sq,recall]))
            vals.append(cl);keys.append((N,name))
            row=int(np.flatnonzero(test)[0]);fixtures.append(p[row]);fixture_rows.append(row)
        details.append(dict(N=N,fit=int(fit.sum()),validation=int(val.sum()),base=int(base.sum()),
            meta_fit=int(sf.sum()),meta_validation=int(sv.sum()),meta_refit=int(stack.sum()),test=int(test.sum()),seconds=time.monotonic()-begin))
    np.savez_compressed(out/'scores.npz',keys=np.asarray(keys,dtype=str),values=np.stack(vals))
    np.savez_compressed(out/'fixtures.npz',keys=np.asarray(keys,dtype=str),values=np.stack(fixtures),rows=fixture_rows)
    dump(out/'folds.json',details)
    return model,j


def dynamics(root,model):
    o=root/'step/fork11'/model
    info=json.loads((o/'prepared.json').read_text())
    dyn=np.load(root/'step/hidden'/model/'dynamics.npz')
    z=np.load(o/'z.npy').reshape(info['M'],-1)
    x=(z-dyn['mean'])/dyn['std']
    for ni,N in enumerate(NS):
        path=o/f'dynamics_N{N}.npy'
        if not path.exists():
            power=np.load(root/'step/hidden'/model/'powers_joint.npy',mmap_mode='r')[ni]
            np.save(path,((x@power)*dyn['std']+dyn['mean']).reshape(info['M'],info['L'],32).astype(np.float32))


def summarize(root,model,B=1000):
    import csv
    o=root/'step/fork11'/model
    info=json.loads((o/'prepared.json').read_text());L,E,k=info['L'],info['E'],info['k']
    ix=np.load(o/'index.npz');P=len(ix['prompts'])
    counts=np.load(o/'counts.npy',mmap_mode='r');within=np.load(o/'within.npy',mmap_mode='r')
    oracle=np.load(o/'oracle.npy',mmap_mode='r');lobo=np.load(o/'lobo.npy',mmap_mode='r')
    assignment=json.loads((root/'clean/split.json').read_text())['assignments']
    testprompts=np.array([i for i,p in enumerate(ix['prompts']) if assignment[str(p)]=='test'])
    rng=np.random.default_rng(SEED)
    weights=np.zeros((B+1,P),np.float64);weights[0,testprompts]=1
    for b in range(1,B+1):
        weights[b,testprompts]=np.bincount(rng.integers(len(testprompts),size=len(testprompts)),minlength=len(testprompts))
    bykey={};layerrows=[];drawkeys=[];drawvalues=[];rows=[];anomalies=[]
    for j in range(L):
        z=np.load(o/f'J{j}/scores.npz')
        for key,values in zip(z['keys'],z['values']):
            N,name=int(key[0]),str(key[1]);bykey.setdefault((N,name),[]).append(values)
    def interval(x):
        return np.quantile(x[1:],[.025,.975]).tolist()
    for ni,N in enumerate(NS):
        test=~ix['train']&ix['valid'][:,ni]
        pid=ix['pid'][test];q=counts[test,ni].astype(np.float64)/8;w=within[test,ni].astype(np.float64)
        num=np.bincount(pid,minlength=P);n=weights@num
        Q=np.zeros((P,L,E),np.float64);Q2=np.zeros((P,L),np.float64);SW=np.zeros_like(Q2)
        OR=np.zeros((P,L,4),np.float64);LO=np.zeros_like(OR)
        np.add.at(Q,pid,q);np.add.at(Q2,pid,np.square(q).sum(-1));np.add.at(SW,pid,w)
        np.add.at(OR,pid,oracle[test,ni]);np.add.at(LO,pid,lobo[test,ni])
        mean=(weights @ Q.reshape(P,-1)).reshape(B+1,L,E)/n[:,None,None]
        V=(weights@Q2-n[:,None]*np.square(mean).sum(-1))/(n[:,None]-1)
        W=(weights@SW)/n[:,None];BB=V-W/8
        O=(weights @ OR.reshape(P,-1)).reshape(B+1,L,4)/n[:,None,None]
        H=(weights @ LO.reshape(P,-1)).reshape(B+1,L,4)/n[:,None,None]
        for (nn,name),layers in bykey.items():
            if nn!=N:continue
            assert len(layers)==L
            values=np.stack(layers,axis=1)
            assert np.array_equal(values[:,:,0],np.broadcast_to(num[:,None],(P,L)))
            scores=(weights@values[:,:,1:].reshape(P,-1)).reshape(B+1,L,5)/n[:,None,None]
            mse=scores[:,:,0]
            error=mse-W/8
            for segment,jj in [('all',list(range(L)))]+[(str(info['layers'][j]),[j]) for j in range(L)]:
                bb=BB[:,jj].sum(-1);ww=W[:,jj].sum(-1);err=error[:,jj].sum(-1)
                rho=bb/(bb+ww);kap=(bb-err)/(bb+ww);ratio=(bb-err)/bb
                brier=(mse[:,jj]+7/8*W[:,jj]).mean(-1)/E
                rs=scores[:,jj,1:].mean(1);os=O[:,jj].mean(1);hs=H[:,jj].mean(1)
                result=dict(model=model,N=N,predictor=name,layer=segment,states=int(n[0]),prompts=int((num>0).sum()),
                    sigma_b2=float(bb[0]),sigma_w2=float(ww[0]),mse_q_trace=float(mse[0,jj].sum()),
                    mse_q_a2_trace=float(err[0]),rho=float(rho[0]),kappa=float(kap[0]),capture=float(ratio[0]),brier=float(brier[0]))
                for metric,x in [('rho',rho),('kappa',kap),('capture',ratio),('brier',brier)]:
                    result[metric+'_low'],result[metric+'_high']=interval(x)
                for bi,b in enumerate(BUDGETS):
                    rr=rs[:,bi];rel=rr/os[:,bi];relheld=rr/hs[:,bi]
                    for metric,x in [(f'recall_{b}k',rr),(f'oracle_{b}k',os[:,bi]),(f'lobo_{b}k',hs[:,bi]),
                                     (f'recall_over_star_{b}k',rel),(f'recall_over_lobo_{b}k',relheld)]:
                        result[metric]=float(x[0]);result[metric+'_low'],result[metric+'_high']=interval(x)
                if segment=='all':
                    rows.append(result)
                    drawkeys.append((N,name));drawvalues.append(np.column_stack([rho,kap,ratio,brier,rs,os,hs,rs/os,rs/hs,
                        bb/(E*len(jj)),ww/(E*len(jj)),err/(E*len(jj))]))
                else:layerrows.append(result)
                if ratio[0]>1+1e-6:
                    anomalies.append(dict(N=N,predictor=name,layer=segment,capture=float(ratio[0]),ci=interval(ratio),
                        significant=bool(interval(ratio)[0]>1),corrected_error=float(err[0])))
                # Direct q8 top-budget ranking is the empirical upper envelope.
                assert np.all(rs<=os+1e-6)
                assert np.allclose(kap/rho,ratio,atol=1e-10)
                assert np.allclose(brier*E*len(jj),err+ww,atol=1e-7)
    for filename,rr in [('scores.csv',rows),('layers.csv',layerrows)]:
        with (o/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');writer.writeheader();writer.writerows(rr)
    np.savez_compressed(o/'bootstrap.npz',keys=np.asarray(drawkeys,dtype=str),values=np.stack(drawvalues),testprompts=ix['prompts'][testprompts])
    dump(o/'validation.json',dict(model=model,anomalies=anomalies,significant_anomalies=sum(r['significant'] for r in anomalies),
        a2_identity=True,empirical_recall_envelope=True,kappa_over_rho_identity=True,
        test_prompt_ids_sha256=hashlib.sha256('\n'.join(ix['prompts'][testprompts]).encode()).hexdigest(),
        bootstrap=B,seed=SEED,negative_kappa_clipped=False,
        confidence='conditional on fitted training parameters and K=8 branch capture; prompt-cluster percentile bootstrap, refits not bootstrapped'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','fit','report'])
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();models=[a.model] if a.model else list(MODELS)
    if a.stage=='prepare':
        for m in models:prepare(a.root,m);dynamics(a.root,m)
    elif a.stage=='fit':
        jobs=[(str(a.root),m,j) for m in models for j in range(json.loads((a.root/'step/fork11'/m/'prepared.json').read_text())['L'])]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for done in pool.map(layer_job,jobs):print('FIT',done,flush=True)
    else:
        for m in models:summarize(a.root,m);print('REPORT',m,flush=True)


if __name__=='__main__':
    main()
