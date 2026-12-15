"""Teaching figures from the original, retained seed-7 policy. No retraining."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from ppo_oscillator import ActorCritic, Config, evaluate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
torch.set_num_threads(1)
model = ActorCritic()
model.load_state_dict(torch.load(ROOT/'results/20261210_main/policy_seed_7.pt', weights_only=True, map_location='cpu'))
model.eval()
cfg = Config()
plt.rcParams.update({'font.size': 12, 'axes.spines.top':False,
                     'axes.spines.right':False, 'savefig.bbox':'tight'})
colors = {'stochastic':'#166b91','feedback':'#333333','zero':'#b85d23'}
labels = {'stochastic':'PPO, sampled actions','feedback':'Fixed feedback','zero':'No applied force'}
traces = {mode:evaluate(model,cfg,[[1.2,0.6]],mode,seed=73,trace=True)
          for mode in colors}
time = np.arange(81)*0.1
for key, ylabel in [('x','Position x'),('v','Velocity v')]:
    fig, ax = plt.subplots(figsize=(7.2,3.5))
    for mode,tr in traces.items():
        ax.plot(time,np.array(tr[key])[:,0],label=labels[mode],color=colors[mode],lw=2)
    ax.axhline(0,color='#777777',lw=.7)
    ax.set(xlabel='Dimensionless physical time (step index × 0.1)',ylabel=ylabel,xlim=(0,8))
    ax.legend(fontsize=10,loc='best');ax.grid(alpha=.18)
    fig.savefig(OUT/f'trajectory_{key}_explained.pdf');plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2,3.1))
force_trace=np.array(traces['stochastic']['u'])[:,0]
ax.step(time,np.r_[force_trace,force_trace[-1]],where='post',color=colors['stochastic'])
ax.set(xlabel='Dimensionless physical time',ylabel='Applied force f',yticks=[-2,0,2],xlim=(0,8))
ax.grid(alpha=.18);fig.savefig(OUT/'trajectory_force_explained.pdf');plt.close(fig)

points=np.array([[1,1],[-1,-1],[0,0]],dtype=np.float32)
obs=np.column_stack((points/1.5,np.ones(3,dtype=np.float32)))
with torch.no_grad():
    dist,_=model(torch.from_numpy(obs));point_probs=dist.probs.numpy()
rows=[]
for name,(x,v),p in zip('ABC',points,point_probs):
    rows.append(dict(point=name,x=float(x),v=float(v),probabilities=p.tolist(),force=int(2*(p.argmax()-1))))
(ROOT/'results/policy_map_points.json').write_text(json.dumps(rows,indent=2))
table='\\begin{tabular}{crrrrr}\\toprule Point & $(x,v)$ & $p(-2)$ & $p(0)$ & $p(+2)$ & Greedy $f$\\\\\\midrule\n'
for row in rows:
    p=row['probabilities']
    table+=f"{row['point']} & $({row['x']:g},{row['v']:g})$ & {p[0]:.3f} & {p[1]:.3f} & {p[2]:.3f} & ${row['force']:+d}$\\\\\n"
table+='\\bottomrule\\end{tabular}\n'
(ROOT/'results/policy_map_points.tex').write_text(table)
x=np.linspace(-1.5,1.5,141);v=x.copy();xx,vv=np.meshgrid(x,v)
grid=np.column_stack((xx.ravel()/1.5,vv.ravel()/1.5,np.ones(xx.size))).astype(np.float32)
with torch.no_grad():
    dist,_=model(torch.from_numpy(grid));p=dist.probs.numpy()
for kind in ['force','probability']:
    fig,ax=plt.subplots(figsize=(5.7,4.3))
    if kind=='force':
        cmap=ListedColormap(['#4575b4','#f2f2f2','#d95f02'])
        im=ax.imshow((2*(p.argmax(1)-1)).reshape(xx.shape),origin='lower',extent=[-1.5,1.5,-1.5,1.5],
                     cmap=cmap,norm=BoundaryNorm([-3,-1,1,3],cmap.N),aspect='equal')
        cb=fig.colorbar(im,ax=ax,ticks=[-2,0,2]);cb.set_label('Most likely force f')
    else:
        im=ax.imshow(p.max(1).reshape(xx.shape),origin='lower',extent=[-1.5,1.5,-1.5,1.5],
                     vmin=1/3,vmax=1,cmap='viridis',aspect='equal')
        cb=fig.colorbar(im,ax=ax,ticks=[1/3,.5,.75,1]);cb.set_label('Largest action probability')
        cb.ax.set_yticklabels(['1/3','0.50','0.75','1.00'])
    for name,(px,pv) in zip('ABC',points):
        ax.plot(px,pv,'o',ms=5,mfc='white',mec='black')
        ax.annotate(name,(px,pv),xytext=(7,7),textcoords='offset points',fontsize=12,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1))
    ax.set(xlabel='Position x',ylabel='Velocity v',title='Seed 7; remaining-time fraction = 1')
    fig.tight_layout();fig.savefig(OUT/f'policy_{kind}_explained.pdf');plt.close(fig)

for advantage,name in [(1,'positive'),(-1,'negative')]:
    ratio=np.linspace(.3,1.7,301)
    fig,ax=plt.subplots(figsize=(6.4,3.2))
    ax.plot(ratio,ratio*advantage,'--',color='#888888',label='Without clipping')
    ax.plot(ratio,np.minimum(ratio*advantage,np.clip(ratio,.8,1.2)*advantage),lw=2.5,color='#166b91',label='PPO objective term')
    ax.axvline(1,color='#aaa',lw=.8);ax.axvline(1.2 if advantage>0 else .8,color='#b85d23',ls=':')
    ax.plot(1,advantage,'o',color='#b85d23')
    ax.set(xlabel='Probability ratio: current / old',ylabel='Objective term (maximize)',title=f'Fixed advantage = {advantage:+d}')
    ax.legend(fontsize=10);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(OUT/f'clipping_{name}_explained.pdf');plt.close(fig)
print(json.dumps(rows,indent=2))
