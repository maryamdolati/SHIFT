import ast, copy, csv, hashlib, importlib, inspect, json, math, os, statistics, sys, textwrap, time
from argparse import Namespace
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from model.KRNO_PTG import KRNO
from lib.evaluation_crypto import compute_all_losses
from lib import utils

pd = importlib.import_module('lib.parse_datasets')
ROOT = Path.cwd()
BASE = Path(os.environ['BASE'])
INIT = ROOT/'experiments_human_activity_calibration_stable/experiment_activity_seed5_stable.ckpt'
DEVICE = torch.device('cuda:0')
DEADLINE = int(os.environ.get('ACTIVITY_DEADLINE', '0'))
TRAIN_CAP, VAL_CAP, EPOCHS = 768, 128, 10
LOG2PI = math.log(2*math.pi)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic_json(p, value):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)


def check_time():
    if DEADLINE and time.time() >= DEADLINE-180:
        raise SystemExit('GPU deadline approaching; incomplete run not counted')


def base_function():
    # Remove only the existing NLL contribution from the returned training loss.
    # Abort rather than guessing if the source has an unsupported layout.
    src = textwrap.dedent(inspect.getsource(compute_all_losses))
    tree = ast.parse(src)
    changes = []
    class Strip(ast.NodeTransformer):
        def visit_Name(self, n):
            if 'nll' in n.id.lower() and isinstance(n.ctx, ast.Load):
                return ast.copy_location(ast.Constant(0.0), n)
            return n
        def visit_Call(self, n):
            f = ast.unparse(n.func).lower()
            if 'nll' in f:
                return ast.copy_location(ast.Constant(0.0), n)
            return self.generic_visit(n)
    def clean(value):
        before = ast.unparse(value)
        after = Strip().visit(copy.deepcopy(value))
        if ast.unparse(after) != before:
            changes.append((before, ast.unparse(after)))
        return after
    def loss_target(t):
        return (isinstance(t, ast.Name) and t.id in ('loss','total_loss','forecast_loss')) or (isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == 'loss')
    class Patch(ast.NodeTransformer):
        def visit_Assign(self, n):
            if any(loss_target(t) for t in n.targets):
                n.value = clean(n.value)
            return self.generic_visit(n)
        def visit_AugAssign(self, n):
            if loss_target(n.target):
                n.value = clean(n.value)
            return self.generic_visit(n)
        def visit_Dict(self, n):
            for i, k in enumerate(n.keys):
                if isinstance(k, ast.Constant) and k.value == 'loss':
                    n.values[i] = clean(n.values[i])
            return self.generic_visit(n)
    tree = Patch().visit(tree)
    if not changes:
        print(src, flush=True)
        raise RuntimeError('Cannot isolate native NLL; no training started')
    print('NATIVE LOSS PATCH:', changes, flush=True)
    ns = dict(compute_all_losses.__globals__)
    exec(compile(ast.fix_missing_locations(tree), '<activity_base>', 'exec'), ns)
    return ns[compute_all_losses.__name__], changes


def install_mc():
    fn = KRNO.forecasting
    src = textwrap.dedent(inspect.getsource(fn))
    old = 'self.last_pred_samples = pred_stack.detach()'
    assert src.count(old) == 1
    src = src.replace(old, 'self._live_mu = pred_stack\n    self._live_lv = logvar_stack\n    '+old)
    ns = dict(fn.__globals__)
    exec(compile(src, '<activity_mc>', 'exec'), ns)
    KRNO.forecasting = ns['forecasting']


def load_data(args, seed):
    manifest = {}
    expected = [('train',3318,TRAIN_CAP,2026),('val',1007,VAL_CAP,2027),('test',1075,1075,2028)]
    def fixed_loader(dataset, *a, **kw):
        split, size, cap, subset_seed = expected[len(manifest)]
        assert len(dataset)==size, (split,len(dataset),size)
        assert bool(kw.get('shuffle',False)) == (split=='train')
        idx = np.sort(np.random.default_rng(subset_seed).choice(size, cap, replace=False)).tolist() if cap<size else list(range(size))
        manifest[split] = {'original':size,'selected':cap,'indices':idx}
        kw['generator'] = torch.Generator().manual_seed(seed+10000+len(manifest))
        return DataLoader(Subset(dataset,idx),*a,**kw)
    old = pd.DataLoader
    pd.DataLoader = fixed_loader
    try:
        data = pd.parse_datasets(args)
    finally:
        pd.DataLoader = old
    assert [data['n_'+s+'_batches'] for s in ('train','val','test')]==[TRAIN_CAP,VAL_CAP,1075]
    return data, manifest


def batch_next(gen):
    b = utils.get_next_batch(gen)
    b = {k:v.to(DEVICE) if torch.is_tensor(v) else v for k,v in b.items()}
    if b['observed_tp'].shape[-1]<2 or b['tp_to_predict'].shape[-1]<2 or not bool(b['mask_predicted_data'].any()):
        return None
    return b


def forecast(model,b,fn,K):
    res,_ = fn(model,b)
    mu,lv = model._live_mu,model._live_lv
    mask=b['mask_predicted_data'].bool(); y=b['data_to_predict']
    assert mu.shape==lv.shape and mu.shape[0]==K and mu.shape[1:]==y.shape==mask.shape
    # B=1: extract only observed target scalars, excluding masked values entirely.
    assert y.shape[0]==1
    mu=mu[:,mask]; lv=lv[:,mask]; y=y[mask]
    var=lv.exp().clamp_min(1e-8)
    return res,mu,var,y


def nlls(mu,var,y):
    lp=-.5*(LOG2PI+var.log()+(mu-y).square()/var)
    joint=lp.sum(-1)
    cond=-joint.mean()/y.numel()
    mix=-(torch.logsumexp(joint,0)-math.log(mu.shape[0]))/y.numel()
    return cond,mix,lp


def A(delta,sd):
    z=delta/sd
    return sd*math.sqrt(2/math.pi)*torch.exp(-.5*z.square())+delta*torch.erf(z/math.sqrt(2))


@torch.no_grad()
def evaluate(model,gen,count,seed,prob=False):
    model.eval(); utils.setup_seed(seed)
    sums={}; n=0; valid=0; skipped=0
    def add(k,v):
        sums[k]=sums.get(k,0.)+float(v)
    for i in range(count):
        check_time()
        b=batch_next(gen)
        if b is None:
            skipped+=1; continue
        r,m,v,y=forecast(model,b,compute_all_losses,32)
        err=m.mean(0)-y; valid+=1; n+=y.numel()
        add('paper_mse',r['mse']); add('paper_mae',r['mae'])
        add('mse',err.square().sum()); add('mae',err.abs().sum())
        if prob:
            _,_,lp=nlls(m,v,y)
            add('marginal_nll',(-torch.logsumexp(lp,0)+math.log(32)).sum())
            pit=(.5*(1+torch.erf((y-m)/(2*v).sqrt()))).mean(0)
            add('pit_mean',pit.sum())
            for level in (50,80,95):
                a=(1-level/100)/2
                add('coverage'+str(level),((pit>=a)&(pit<=1-a)).sum())
            add('u_temporal',m.var(0,unbiased=False).sum())
            add('u_value',v.mean(0).sum())
            for start in range(0,y.numel(),256):
                z=y[start:start+256]; mm=m[:,start:start+256]; vv=v[:,start:start+256]
                t1=A(mm-z,vv.sqrt()).mean(0)
                t2=A(mm[:,None]-mm[None,:],(vv[:,None]+vv[None,:]).sqrt()).mean((0,1))
                add('crps',(t1-.5*t2).sum())
    assert n>0 and valid+skipped==count
    out={k:v/(valid if k.startswith('paper_') else n) for k,v in sums.items()}
    out.update(scalar_observations=n,valid_sequences=valid,skipped_sequences=skipped,attempted_sequences=count)
    if prob:
        out['rmse']=math.sqrt(out['mse'])
        out['calibration_error']=sum(abs(out['coverage'+str(c)]-c/100) for c in (50,80,95))/3
        out['u_total']=out['u_temporal']+out['u_value']
        out['temporal_share_percent']=100*out['u_temporal']/max(out['u_total'],1e-30)
    assert all(math.isfinite(v) for v in out.values())
    return out


def run(K,seed,obj):
    check_time(); assert torch.cuda.is_available()
    out=BASE/'fast_runs'/obj/f'K{K}_seed{seed}'; out.mkdir(parents=True,exist_ok=True)
    sources={str(p):sha(p) for p in (INIT,Path(__file__),Path(inspect.getfile(KRNO)),Path(inspect.getfile(compute_all_losses)),Path(inspect.getfile(pd)),ROOT/'../data/activity/processed/data.pt')}
    cfg=dict(K_train=K,K_eval=32,seed=seed,objective=obj,epochs=EPOCHS,train_cap=TRAIN_CAP,val_cap=VAL_CAP,test_cap=1075,lr=2e-5,weight_decay=1e-6,accumulation=4,patience=8,grad_clip=.3,nll_weight=.001,variance_floor=1e-8,initialization='shared stable seed5 epoch77; historical data provenance unverified',source_hashes=sources)
    result=out/'result.json'
    if result.exists():
        old=json.loads(result.read_text()); assert old['config']==cfg and (out/'best.pt').is_file()
        print('SKIP verified completed',out,flush=True); return
    fn,changes=base_function(); install_mc()
    ck=torch.load(INIT,map_location='cpu',weights_only=False)
    args=ck['args']; args=Namespace(**args) if isinstance(args,dict) else args
    args.device=DEVICE; args.history=3000; args.batch_size=1; args.seed=seed
    utils.setup_seed(seed)
    model=KRNO(ck['hparams']).to(DEVICE); model.load_state_dict(ck['model_state_dict'],strict=True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==179670
    model.mc_samples_train=K; model.mc_samples_eval=32
    model.lambda_smooth=2e-4; model.lambda_entropy=5e-5; model.lambda_kl=0.; model.lambda_length=1e-4
    data,manifest=load_data(args,seed)
    atomic_json(out/'subset_manifest.json',manifest)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=1e-6)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=2)
    best=float('inf'); best_epoch=0; history=[]
    for epoch in range(1,EPOCHS+1):
        check_time(); start=time.monotonic(); utils.setup_seed(seed*1000+epoch)
        model.train(); opt.zero_grad(set_to_none=True); pending=0; total=0.; seen=0
        def step(n):
            for p in model.parameters():
                if p.grad is not None: p.grad.div_(n)
            torch.nn.utils.clip_grad_norm_(model.parameters(),.3,error_if_nonfinite=True)
            opt.step(); opt.zero_grad(set_to_none=True)
        for i in range(TRAIN_CAP):
            check_time(); b=batch_next(data['train_dataloader'])
            if b is None: continue
            r,m,v,y=forecast(model,b,fn,K)
            assert r['loss'].requires_grad and m.requires_grad and v.requires_grad
            c,mix,_=nlls(m,v,y)
            if seen==0: assert float(mix)<=float(c)+1e-5
            loss=r['loss']+.001*(c if obj=='conditional' else mix)+model.ptg_regularization()
            assert torch.isfinite(loss)
            loss.backward(); pending+=1; seen+=1; total+=float(loss.detach())
            if pending==4: step(pending); pending=0
        if pending: step(pending)
        assert seen>0
        val=evaluate(model,data['val_dataloader'],VAL_CAP,100000+seed)
        score=val['paper_mse']; sched.step(score)
        if score<best:
            best=score; best_epoch=epoch
            tmp=out/'best.tmp'; torch.save(model.state_dict(),tmp); tmp.replace(out/'best.pt')
        row=dict(epoch=epoch,train_loss=total/seen,train_valid=seen,val_mse=score,lr=opt.param_groups[0]['lr'],seconds=round(time.monotonic()-start,2))
        history.append(row); atomic_json(out/'history.json',history)
        print('EPOCH',K,seed,obj,row,flush=True)
        if epoch-best_epoch>=8: break
    assert best_epoch>0
    model.load_state_dict(torch.load(out/'best.pt',map_location=DEVICE,weights_only=True),strict=True)
    test=evaluate(model,data['test_dataloader'],1075,200000+seed,True)
    atomic_json(result,dict(config=cfg,base_patch=changes,best_epoch=best_epoch,best_val_mse=best,metrics=test,parameters=179670,gpu=torch.cuda.get_device_name(0)))
    print('COMPLETE',K,seed,obj,test,flush=True)


def summarize():
    rows=[]
    for p in sorted((BASE/'fast_runs').glob('*/*/result.json')):
        r=json.loads(p.read_text()); c=r['config']
        rows.append(dict(objective=c['objective'],K_train=c['K_train'],seed=c['seed'],best_epoch=r['best_epoch'],best_val_mse=r['best_val_mse'],**r['metrics']))
    print('COMPLETE RUNS',len(rows),'/20',flush=True)
    if not rows: return
    dest=BASE/'fast_summary'; dest.mkdir(exist_ok=True)
    with (dest/'all_runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for K in (2,4):
        for obj in ('conditional','mixture'):
            group=[r for r in rows if r['K_train']==K and r['objective']==obj]
            if not group: continue
            entry=dict(K_train=K,objective=obj,n=len(group))
            for k in rows[0]:
                if k in ('objective','K_train','seed'): continue
                values=[r[k] for r in group]; entry[k+'_mean']=statistics.mean(values); entry[k+'_std']=statistics.stdev(values) if len(values)>1 else None
            summary.append(entry)
    atomic_json(dest/'paper_summary.json',summary)
    with (dest/'paper_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print('SUMMARY:',dest,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='summary': summarize()
    else: run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
