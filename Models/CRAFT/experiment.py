"""Paper CRAFT. Train with BPR, select by pre-test AP, score official candidates once."""
from .data import DATA, ROOT, arrays, write, read, log, now, sha, directory, check, prefix, official, report, gpu
from .recent import history, negative_times
from .history import batches
from .model import CRAFT
from .train import scores, train_step
from .test import reciprocal_rank
import argparse, gc, time
from importlib.metadata import version
import numpy as np
import jittor as jt

BS = 400
SEED = 0
CHECKPOINT_SECONDS = 480

def peak_mib(previous=0.):
    # The Windows runner counts allocations in Jittor's CUDA device allocator.
    # With an unmodified installation, sample the CUDA pool instead.
    if hasattr(jt.flags, 'course_cuda_peak'):
        size = jt.flags.course_cuda_peak
    else:
        size = jt.get_mem_info().total_cuda_used
    return max(previous, size / 2**20)

def reset_peak():
    if hasattr(jt.flags, 'course_cuda_peak'):
        jt.flags.course_cuda_peak = jt.flags.course_cuda_live

def configuration(name, tr):
    maximum=int(tr[1].max()) if name in ('Yelp','Taobao') else int(tr[:2].max())
    return dict(n_layers=1 if name=='Patent' else 2,n_heads=2,hidden_size=128,
        hidden_dropout_prob=.2,attn_dropout_prob=.1 if name=='Taobao' else .2,
        hidden_act='gelu',layer_norm_eps=1e-12,initializer_range=.02,n_nodes=maximum,
        max_seq_length=90 if name=='YouTube' else 60,loss_type='BPR',use_pos=True,
        input_cat_time_intervals=False,output_cat_time_intervals=True,
        output_cat_repeat_times=False,num_output_layer=2,emb_dropout_prob=.2,skip_connection=False)

def build(cfg):
    np.random.seed(SEED)
    jt.set_global_seed(SEED)
    net=CRAFT(**cfg)
    net.set_min_idx(1,1)
    return net

def load(net,state):
    target=net.state_dict()
    check(set(state)==set(target),'Incompatible keys')
    for k,t in target.items():
        w=np.asarray(state[k])
        check(list(t.shape)==list(w.shape) and np.isfinite(w).all(),'Invalid tensor '+k)
        t.assign(jt.array(w))
    net.eval()

def best(net,path):
    w={k:v.numpy() for k,v in net.state_dict().items()}
    check(all(np.isfinite(v).all() for v in w.values()),'Nonfinite weight')
    arrays(path,**w)

def save_resume(path,net,opt,rng,starts,info):
    x={k:v.numpy() for k,v in net.state_dict().items()}
    for key in ('m','values'):
        for i,v in enumerate(opt.param_groups[0][key]):
            x[key+'_'+str(i)]=v.numpy()
    gen=rng.get_state()
    import json
    arrays(path,**x,order=starts,state=gen[1],position=gen[2],steps=opt.n_step,metadata=json.dumps(info))

def resume(path,net,opt,rng,starts):
    import json
    with np.load(path,allow_pickle=False) as z:
        load(net,{k:z[k] for k in net.state_dict()})
        for key in ('m','values'):
            for i,v in enumerate(opt.param_groups[0][key]):
                v.assign(jt.array(z[key+'_'+str(i)]))
        opt.n_step=int(z['steps'])
        rng.set_state(('MT19937',z['state'],int(z['position']),0,0.))
        starts[:]=z['order']
        return json.loads(str(z['metadata']))

def epoch_samples(rng,starts,size,lo,hi):
    """Replay the exact shuffle and per-block negatives from the epoch start."""
    rng.shuffle(starts)
    neg=np.empty(size,'i')
    for s in starts:
        block=neg[s:s+BS]
        block[:]=rng.randint(lo,hi+1,size=len(block))
    return neg

def ap_per_batch(z):
    # sklearn average_precision_score with ties grouped at identical thresholds.
    check(np.isfinite(z).all(),'Nonfinite validation logits')
    y=np.arange(z.size)<len(z)
    s=z.T.reshape(-1)
    order=np.argsort(-s,kind='stable')
    ranks=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(order)-1]
    pos=y[order].cumsum()[ranks]
    return float((np.diff(np.r_[0,pos])*pos/(ranks+1)).sum()/len(z))

def finite_score(net,b):
    z=scores(net,b).numpy()
    check(np.isfinite(z).all(),'Nonfinite scores')
    return z

def map_unseen(x,capacity):
    # Training-only vocabulary. Keep unseen IDs distinct in the graph, use the
    # existing padding embedding at readout when an ID lies outside the table.
    return x if x.max()<=capacity else np.where(x<=capacity,x,0).astype('i')

def evaluate_dev(net,dev,bs=BS):
    net.eval()
    ap=[]
    with jt.no_grad():
        for i in range(0,len(dev['c']),bs):
            b={k:v[i:i+bs] for k,v in dev.items()}
            z=finite_score(net,b)
            ap.append(ap_per_batch(z))
    return float(np.mean(ap))

def inputs(tr,dev,cfg):
    width=cfg['max_seq_length']
    cap=cfg['n_nodes']
    nr=tr.shape[1]
    h=np.empty((nr,width),'i')
    lp=np.empty((nr,1),'i')
    history(tr,None,np.ascontiguousarray(tr[1].reshape(-1,1)),width,h,lp)
    q=nr+np.flatnonzero(dev[3]==1).astype('i')
    data=np.concatenate([tr,dev[:3]],axis=1)
    lo,hi=int(tr[1].min()),int(tr[1].max())
    neg=np.random.RandomState(1).randint(lo,hi+1,size=len(q),dtype='i')
    c=np.column_stack((data[1,q],neg))
    last=np.empty_like(c)
    hv=np.empty((len(c),width),'i')
    history(data,q,c,width,hv,last)
    val=dict(h=map_unseen(hv,cap),c=map_unseen(c,cap),t=data[2,q],last=last)
    return h,lp[:,0],val,lo,hi

def fit(name,d):
    if (d/'frozen.json').is_file():
        return read(d/'frozen.json')
    reset_peak()
    start=time.perf_counter()
    tr,dev=prefix(name)
    cfg=configuration(name,tr)
    check(int(tr[1].min())==1,'Start ID')
    net=build(cfg)
    opt=jt.nn.Adam(list(net.parameters()),lr=.0001)
    rng=np.random.RandomState(SEED)
    size=tr.shape[1]
    starts=np.arange(0,size,BS)
    rng.shuffle(starts)
    state=dict(epochs=[],best_ap=-1.,best_epoch=0,patience=5,seconds=0.,resumes=0)
    latest=d/'resume.npz'
    if latest.exists():
        state=resume(latest,net,opt,rng,starts)
        state['resumes']+=1
    partial=state.pop('partial',None)
    if partial is not None:
        check(partial['epoch']==len(state['epochs'])+1 and partial['dataset']==name
              and partial['cursor']==partial['skipped']+len(partial['losses'])
              and 0<partial['cursor']<=len(starts) and
              opt.n_step==sum(q['updates'] for q in state['epochs'])+len(partial['losses']),
              'Partial checkpoint inconsistent with optimizer')
        log(name,'resume epoch',partial['epoch'],'at batch',partial['cursor'],'of',len(starts))
    log(name,'training from',len(state['epochs']),'rows',size,'params',cfg)
    h,lp,val,lo,hi=inputs(tr,dev,cfg)
    setup_s=time.perf_counter()-start
    state['peak_mib']=peak_mib(state.get('peak_mib',0.))
    write(d/'config.json',dict(parameters=cfg,optimizer='Adam',lr=.0001,seed=SEED,batch_size=BS,
         selection='mean validation AP over batches',max_epochs=100,patience=5,
         train_rows=size,validation_rows=len(val['t']),negative_range=[lo,hi],data=DATA[name],
         unknown_embedding='padding row outside training vocabulary',freeze_before_test=True,
         setup_seconds=setup_s,versions={k:version(k) for k in ('numpy','pandas','jittor','jittor-geometric')}))
    log(name,'preparation seconds',round(setup_s,2))
    for ep in range(len(state['epochs'])+1,101):
        if state['patience']==0:
            break
        t0=time.perf_counter()-(partial['elapsed_s'] if partial else 0.)
        net.train()
        # Keep pre-shuffle state for intermediate saves. The epoch-end checkpoint
        # instead contains the state immediately preceding next epoch's shuffle.
        epoch_rng=np.random.RandomState(0)
        epoch_rng.set_state(rng.get_state())
        epoch_order=starts.copy()
        neg=epoch_samples(rng,starts,size,lo,hi)
        ln=negative_times(tr,neg,int(tr[:2].max()))
        if ep==1:
            subset=np.arange(min(4000,size))
            trial=next(batches(tr,subset,neg[subset],cfg['max_seq_length'],len(subset)))
            np.testing.assert_array_equal(h[subset],trial['h'])
            np.testing.assert_array_equal(np.column_stack((lp[subset],ln[subset])),trial['last'])
        losses=partial['losses'] if partial else []
        skipped=partial['skipped'] if partial else 0
        cursor=partial['cursor'] if partial else 0
        partial=None
        next_checkpoint=time.perf_counter()+CHECKPOINT_SECONDS
        for j,s in enumerate(starts[cursor:],cursor+1):
            sl=slice(s,s+BS)
            h0=h[sl]
            if not h0.any():
                skipped+=1
                continue
            b=dict(h=h0,c=np.column_stack((tr[1,sl],neg[sl])),t=tr[2,sl],last=np.column_stack((lp[sl],ln[sl])))
            v=train_step(net,opt,b)
            check(v is not None and np.isfinite(v),'Bad training loss')
            losses.append(v)
            if len(losses) in (1,50,500) or len(losses)%1000==0:
                state['peak_mib']=peak_mib(state['peak_mib'])
                write(d/'live.json',dict(updated_utc=now(),epoch=ep,batch=j,batches=len(starts),
                      updates=len(losses),optimizer_steps=opt.n_step,mean_loss=float(np.mean(losses)),
                      elapsed_s=time.perf_counter()-t0,peak_mib=state['peak_mib']))
                log(name,'epoch',ep,'steps',len(losses),'loss',np.mean(losses),'s',round(time.perf_counter()-t0,1))
            if (time.perf_counter()>=next_checkpoint or
                    (len(losses)==1000 and ep==1)):
                state['peak_mib']=peak_mib(state['peak_mib'])
                block=dict(epoch=ep,dataset=name,cursor=j,losses=losses,skipped=skipped,
                           elapsed_s=time.perf_counter()-t0)
                save_resume(latest,net,opt,epoch_rng,epoch_order,dict(state,partial=block))
                write(d/'progress.json',dict(saved_utc=now(),epoch=ep,batch=j,batches=len(starts),
                      updates=len(losses),optimizer_steps=opt.n_step,resumes=state['resumes']))
                log(name,'saved epoch',ep,'batch',j,'of',len(starts))
                next_checkpoint=time.perf_counter()+CHECKPOINT_SECONDS
        check(len(losses)>0,'No updates')
        check(len(losses)+skipped==len(starts),'Incomplete training epoch')
        val_ap=evaluate_dev(net,val)
        jt.sync_all(True)
        state['peak_mib']=peak_mib(state['peak_mib'])
        elapsed=time.perf_counter()-t0
        state['seconds']+=elapsed
        line=dict(epoch=ep,loss=float(np.mean(losses)),updates=len(losses),skipped=skipped,ap=val_ap,elapsed_s=elapsed)
        state['epochs'].append(line)
        if val_ap>state['best_ap']:
            state.update(best_epoch=ep,best_ap=val_ap)
            best(net,d/'best.npz')
        else:
            # The archived training loop counts non-improving epochs cumulatively.
            state['patience']-=1
        save_resume(latest,net,opt,rng,starts,state)
        write(d/'history.json',state)
        write(d/'progress.json',dict(saved_utc=now(),epoch=ep,batch=len(starts),batches=len(starts),
              updates=len(losses),optimizer_steps=opt.n_step,resumes=state['resumes'],ap=val_ap))
        log(name,'completed',line,'best epoch',state['best_epoch'],'patience',state['patience'])
    lock=dict(params=cfg,checkpoint='best.npz',sha256=sha(d/'best.npz'),best_epoch=state['best_epoch'],
              best_ap=state['best_ap'],train_seconds=state['seconds'],epochs=len(state['epochs']),
              train_peak_mib=state['peak_mib'],
              training='from scratch',resumes=state['resumes'],frozen_utc=now())
    write(d/'frozen.json',lock)
    return lock

def evaluate(name,d,lock):
    reset_peak()
    path=d/lock['checkpoint']
    check(sha(path)==lock['sha256'],'Changed checkpoint')
    cfg=lock['params']
    net=build(cfg)
    with np.load(path, allow_pickle=False) as z:
        load(net,z)
    e,q,ns=official(name)
    tic=time.perf_counter()
    h=np.empty((len(q),cfg['max_seq_length']),'i')
    c=np.column_stack((e[1,q],np.asarray(ns,dtype='i')))
    last=np.empty_like(c)
    history(e,q,c,h.shape[1],h,last)
    check((last<e[2,q,None]).all(),'Current edge visible')
    rr=np.empty(len(q),'d')
    rng=np.random.RandomState(732106)
    ties=0
    unseen=0
    peak=peak_mib()
    with jt.no_grad():
        for i in range(0,len(q),256):
            sl=slice(i,i+256)
            pos=rng.random_sample(c[sl].shape).argsort(axis=1)
            ids=np.take_along_axis(c[sl],pos,axis=1)
            unseen+=int((ids>cfg['n_nodes']).sum())
            b=dict(h=map_unseen(h[sl],cfg['n_nodes']),c=map_unseen(ids,cfg['n_nodes']),t=e[2,q[sl]],last=np.take_along_axis(last[sl],pos,axis=1))
            z=finite_score(net,b)
            ties+=int((np.ptp(z,axis=1)==0).sum())
            rr[sl]=reciprocal_rank(z,pos.argmin(1))
            if i%131072==0:
                peak=peak_mib(peak)
                log(name,'tested',i+len(z),'/',len(q))
    jt.sync_all(True)
    peak=peak_mib(peak)
    check(ties<len(q),'All rows tied')
    report(d,name,rr,**lock,test_seconds=time.perf_counter()-tic,all_tied=ties,unseen_slots=unseen,
           test_peak_mib=peak,peak_gpu_mib=max(peak, lock.get('train_peak_mib',0.)),
           memory_measurement=('Jittor CUDA allocator high-water mark' if hasattr(jt.flags,'course_cuda_peak')
                               else 'sampled Jittor CUDA pool'),shuffle_seed=732106)

def run(name):
    mode='fresh'
    d=directory(name,mode)
    if (d/'metrics.json').exists():
        log(name,mode,'complete')
        return
    gpu()
    lock=fit(name,d)
    if lock:
        gc.collect()
        jt.sync_all(True)
        jt.gc()
        evaluate(name,d,lock)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DATA)
    args=parser.parse_args()
    # Prevent two scheduled workers from writing the same best/resume files.
    # The OS releases the byte lock on exit, including an interrupted run.
    import errno, os
    with (directory(args.dataset,'fresh')/'run.lock').open('a+b') as guard:
        guard.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(guard.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            if err.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):
                raise
            log(args.dataset,'fresh','already active in another worker')
        else:
            run(args.dataset)
