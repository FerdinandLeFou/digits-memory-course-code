"""Audit raw runs, aggregate paired seeds, and plot publication-ready figures."""
import os
os.environ.setdefault("MPLCONFIGDIR", str(__import__('pathlib').Path(__file__).resolve().parent/'tmp/mpl'))
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if (ROOT/'.deps').exists():
    sys.path.insert(0,str(ROOT/'.deps'))
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from experiment import MLP, load_data, split_train, metrics

LABELS = {'finetune':'Fine-tune', 'repeat_current':'Current repeat', 'fifo_100':'FIFO-100',
          'reservoir_20':'Reservoir-20', 'reservoir_100':'Reservoir-100',
          'reservoir_500':'Reservoir-500', 'balanced_100':'Balanced-100', 'joint':'Joint (offline)'}
COLORS = {'finetune':'#7b8794', 'repeat_current':'#687787', 'fifo_100':'#d39745',
          'reservoir_20':'#73a8c8', 'reservoir_100':'#1761a0', 'reservoir_500':'#42a58a',
          'balanced_100':'#8c69a3', 'joint':'#253e55'}


def main():
    cfg = json.loads((ROOT/'configs/protocol.json').read_text(encoding='utf-8'))
    runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((ROOT/'results').glob('*.json'))
            if p.name != 'summary.json']
    expected = {(o,m,s) for o,ms in [('forward',cfg['main_methods']),('reverse',cfg['robustness_methods']),('permuted',cfg['robustness_methods'])]
                for m in ms for s in cfg['seeds']}
    actual = {(r['order'],r['method'],r['seed']) for r in runs}
    assert actual == expected and len(runs) == 70
    raw,y,raw_test,yt = load_data()
    tr,va = split_train(y)
    protocol_sha = hashlib.sha256((ROOT/'configs/protocol.json').read_bytes()).hexdigest()
    source_sha = hashlib.sha256((ROOT/'experiment.py').read_bytes()).hexdigest()
    for r in runs:
        assert r['protocol_sha256']==protocol_sha and r['source_sha256']==source_sha
        assert r['config']==cfg and r['updates']==2000
        assert r['processed_examples']==(61200 if r['method']=='finetune' else 122400)
        for snap in r['memory_snapshots']:
            assert np.isin(snap['ids'],tr).all() and not np.isin(snap['ids'],va).any()
            assert len(snap['ids'])<=r['memory_capacity']
        model = MLP(r['seed'])
        weights = np.load(ROOT/'results'/f"{r['order']}_{r['method']}_s{r['seed']}.npz")
        model.params = [weights[f'p{i}'] for i in range(6)]
        pred = model.predict(raw_test.astype(float)/16)
        assert np.array_equal(pred,r['final_predictions'])
        assert abs(metrics(r['test_matrix'])['final_accuracy']-r['metrics']['final_accuracy'])<1e-12
    for seed in cfg['seeds']:
        a = next(r for r in runs if (r['order'],r['method'],r['seed'])==('forward','finetune',seed))
        b = next(r for r in runs if (r['order'],r['method'],r['seed'])==('forward','repeat_current',seed))
        assert a['final_predictions']==b['final_predictions']
    summary = {'run_count':len(runs),'protocol_sha256':protocol_sha,'source_sha256':source_sha,
               'train_count':len(tr),'validation_count':len(va),'test_count':len(yt),'groups':{},'paired':{},
               'audit':'All 70 protocol/source hashes, configurations, checkpoint predictions, memory isolation, step counts and duplicate controls passed.'}
    groups = {}
    for o,m,s in sorted(expected):
        groups[(o,m)] = [r for r in runs if r['order']==o and r['method']==m]
    rows=[]
    for (o,m), group in groups.items():
        row={'order':o,'method':m,'n':len(group)}
        for key in ['final_accuracy','forgetting','old_accuracy','new_accuracy']:
            values=np.array([r['metrics'][key] for r in group])*100
            row[key+'_mean']=float(values.mean())
            row[key+'_sd']=float(values.std(ddof=1))
        row['validation_accuracy_mean']=float(np.mean([r['validation_metrics']['final_accuracy'] for r in group])*100)
        row['seconds_mean']=float(np.mean([r['seconds'] for r in group]))
        row['payload_bytes']=group[0]['payload_bytes']
        summary['groups'][f'{o}/{m}']=row
        rows.append(row)
    for a,b in [('reservoir_100','repeat_current'),('balanced_100','reservoir_100'),('reservoir_500','reservoir_100')]:
        ra=sorted(groups[('forward',a)],key=lambda r:r['seed'])
        rb=sorted(groups[('forward',b)],key=lambda r:r['seed'])
        d=np.array([x['metrics']['final_accuracy']-y['metrics']['final_accuracy'] for x,y in zip(ra,rb)])*100
        margin=2.7764451051977987*d.std(ddof=1)/np.sqrt(5)
        summary['paired'][f'{a}-{b}']={'delta_pp':float(d.mean()),'sd_pp':float(d.std(ddof=1)),
            't95_ci_pp':[float(d.mean()-margin),float(d.mean()+margin)],'per_seed_pp':d.tolist(),
            'interpretation':'Descriptive paired t interval, df=4; variation over training seeds on one fixed split, not population uncertainty.'}
    out=ROOT/'output'; out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    flat=[]
    for r in runs:
        flat.append({'order':r['order'],'method':r['method'],'seed':r['seed'],**{k:v for k,v in r['metrics'].items() if k!='seen_curve'},
                     'updates':r['updates'],'processed_examples':r['processed_examples'],'seconds':r['seconds']})
    with (out/'per_seed_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    figs=out/'figures';figs.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':160,'savefig.dpi':220})
    fig,axs=plt.subplots(1,2,figsize=(10.4,3.35),layout='constrained')
    for m in ['repeat_current','fifo_100','reservoir_20','reservoir_100','reservoir_500','balanced_100']:
        data=np.array([r['metrics']['seen_curve'] for r in groups['forward',m]])*100
        mean,sd=data.mean(axis=0),data.std(axis=0,ddof=1)
        axs[0].plot(range(1,6),mean,'o-',label=LABELS[m],color=COLORS[m],lw=1.8,ms=3)
        axs[0].fill_between(range(1,6),mean-sd,mean+sd,color=COLORS[m],alpha=.12)
    axs[0].set(xlabel='Tasks learned',ylabel='Seen-task accuracy (%)',xticks=range(1,6),ylim=(10,103),title='A  Learning trajectory')
    axs[0].legend(fontsize=7.5,ncol=2,loc='lower left',frameon=False)
    cap=[20,100,500]
    means=[summary['groups'][f'forward/reservoir_{c}']['final_accuracy_mean'] for c in cap]
    sd=[summary['groups'][f'forward/reservoir_{c}']['final_accuracy_sd'] for c in cap]
    axs[1].errorbar(cap,means,yerr=sd,fmt='o-',color=COLORS['reservoir_100'],capsize=4,lw=2)
    for c,v in zip(cap,means):axs[1].annotate(f'{v:.1f}',(c,v),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    axs[1].axhline(summary['groups']['forward/joint']['final_accuracy_mean'],ls='--',color=COLORS['joint'],label='Offline joint reference')
    axs[1].set(xscale='log',xticks=cap,xticklabels=[str(c) for c in cap],ylim=(55,102),xlabel='Exemplar capacity (log scale)',ylabel='Final task-average accuracy (%)',title='B  Capacity sensitivity')
    axs[1].xaxis.set_minor_locator(NullLocator())
    axs[1].legend(fontsize=8,loc='lower right',frameon=False)
    for ax in axs:ax.grid(alpha=.16)
    fig.savefig(figs/'learning_capacity.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(10.4,3.1),layout='constrained')
    for ax,m in zip(axs,['repeat_current','fifo_100','reservoir_100']):
        a=np.mean([r['test_matrix'] for r in groups['forward',m]],axis=0)*100
        im=ax.imshow(a,vmin=0,vmax=100,cmap='Blues')
        for i in range(5):
            for j in range(5):
                ax.text(j,i,f'{a[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if a[i,j]>55 else '#203a54')
        ax.set(title=LABELS[m],xlabel='Task tested',ylabel='Stage learned',xticks=range(5),yticks=range(5),xticklabels=range(1,6),yticklabels=range(1,6))
    fig.colorbar(im,ax=axs,shrink=.8,label='Ten-way accuracy (%)')
    fig.savefig(figs/'task_matrices.png');plt.close(fig)
    # Memory just before task 5, representative seed fixed at 0; no best-seed selection.
    fig,axs=plt.subplots(1,2,figsize=(10.4,3.1),layout='constrained')
    for j,m in enumerate(['fifo_100','reservoir_100','balanced_100']):
        r=next(r for r in groups['forward',m] if r['seed']==0)
        counts=np.array(r['memory_snapshots'][3]['counts'])
        axs[0].bar(np.arange(10)+(j-1)*.23,counts,width=.23,label=LABELS[m],color=COLORS[m])
    axs[0].set(xlabel='Digit class',ylabel='Stored examples',xticks=range(10),title='A  Memory before the last task (seed 0)')
    axs[0].legend(fontsize=8,frameon=False)
    xx=np.arange(3)
    for j,m in enumerate(cfg['robustness_methods']):
        vals=[summary['groups'][f'{o}/{m}']['final_accuracy_mean'] for o in cfg['orders']]
        errs=[summary['groups'][f'{o}/{m}']['final_accuracy_sd'] for o in cfg['orders']]
        axs[1].bar(xx+(j-1)*.24,vals,width=.24,yerr=errs,capsize=2,label=LABELS[m],color=COLORS[m])
    axs[1].set(xticks=xx,xticklabels=['Forward','Reverse','Permuted'],ylabel='Final accuracy (%)',ylim=(0,105),title='B  Task-order sensitivity (5 seeds each)')
    axs[1].legend(fontsize=7.5,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.19),ncol=3)
    fig.savefig(figs/'coverage_order.png');plt.close(fig)
    # Illustrative deterministic cases: first six recoveries, then first four residual errors.
    base=next(r for r in groups['forward','repeat_current'] if r['seed']==0)
    rep=next(r for r in groups['forward','reservoir_100'] if r['seed']==0)
    pb,pr=np.array(base['final_predictions']),np.array(rep['final_predictions'])
    recovered=np.flatnonzero((pb!=yt)&(pr==yt)&(yt<8))[:6]
    residual=np.flatnonzero(pr!=yt)[:4]
    case_ids=np.concatenate([recovered,residual])
    fig,axs=plt.subplots(2,5,figsize=(9.8,4.0),layout='constrained')
    cases=[]
    for ax,i in zip(axs.flat,case_ids):
        ax.imshow(raw_test[i].reshape(8,8),cmap='gray_r',vmin=0,vmax=16,interpolation='nearest')
        ax.set_title(f'#{i} true {yt[i]}\nrepeat {pb[i]} / replay {pr[i]}',fontsize=8.5)
        ax.axis('off');cases.append({'test_row':int(i),'true':int(yt[i]),'repeat':int(pb[i]),'replay':int(pr[i])})
    fig.savefig(figs/'cases.png');plt.close(fig)
    (out/'cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    (out/'audit.txt').write_text(summary['audit']+'\n'+json.dumps(summary['paired'],indent=2),encoding='utf-8')
    print(json.dumps({'audit':summary['audit'],'paired':summary['paired'],'groups':summary['groups']},indent=2))


if __name__=='__main__':main()
