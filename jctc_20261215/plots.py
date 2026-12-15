from pathlib import Path
import csv,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
D=args.data/'jctc_20261215'
W=O=args.out
O.mkdir(parents=True,exist_ok=True)
# CS_PEER_PALETTE and CS_SUPPORT_COLORS, academic-figure
CS_PEER_PALETTE=('#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9')
CS_SUPPORT_COLORS=dict(text='#333333',axis='#4D4D4D',grid='#E0E0E0',gray='#767676')
blue,red,green=CS_PEER_PALETTE[:3]
ink,edge,grid,gray=CS_SUPPORT_COLORS.values()
mpl.rcParams.update({'font.family':('Arial' if any(f.name=='Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'),'mathtext.fontset':'stixsans','font.size':8.5,'axes.labelsize':8.5,
'text.color':ink,'axes.edgecolor':edge,'axes.labelcolor':ink,'xtick.color':edge,'ytick.color':edge,
'axes.linewidth':.65,'pdf.fonttype':42,'xtick.labelsize':8,'ytick.labelsize':8,
'xtick.major.size':2.6,'ytick.major.size':2.6})
def read(n):
 with (D/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(f,n):
 f.savefig(O/(n+'.pdf'),metadata=dict(CreationDate=None))
 f.savefig(W/(n+'.png'),dpi=165)
 plt.close(f)
resources=['MP','AFLOW']
fracs=['label_fraction_%03d'%i for i in [1,5,10]]
budgets=['1%','5%','10%']
V={(x['resource'],x['fraction'],x['variant'],x['fold'],x['seed']):[float(x['plot_'+t+'_mae_gpa']) for t in 'kg'] for x in read('validation_runs.csv')}
assert len(V)==486
dif={}
for r in resources:
 for b in fracs:
  keys=sorted((fold,seed) for rr,bb,v,fold,seed in V if (rr,bb,v)==(r,b,'lowlabel_full_correct'))
  def group(v):return np.array([V[r,b,'lowlabel_'+v,i,j] for i,j in keys])
  dif[r,b]=group('full_correct')-group('structure')
  assert dif[r,b].shape==(27,2)
  for v in ['structure','full_correct','full_shuffled']:
   row=next(a for a in read('validation_by_budget.csv') if (a['resource'],a['fraction'],a['variant'])==(r,b,'lowlabel_'+v))
   np.testing.assert_allclose(group(v).mean(0),[float(row[k+'_mae_gpa_mean']) for k in 'kg'],atol=1e-6)
ext={(a['resource'],a['budget'],a['target']):[float(a[c]) for c in ['delta_vs_structure','saved_ci_lower','saved_ci_upper']] for a in read('external_primary_recomputed.csv')}
assert len(ext)==12 and sum(t[2]<0 for t in ext.values())==6
raw=dict(arms=json.loads((D/'external_arms.json').read_bytes()))
arms={(a['resource'],a['fraction'],a['variant'].removeprefix('lowlabel_')):a for a in raw['arms']}
def mae(r,b,v,t):return arms[r,b,v]['completed_run_descriptive'][t]['mean_run_MAE_GPa']
for (r,b,t),x in ext.items():assert abs(x[0]-(mae(r,b,'full_correct',t)-mae(r,b,'structure',t)))<1e-9
audit=[]
for external in [False,True]:
 f,axs=plt.subplots(1,2,figsize=(6.46,2.34))
 f.subplots_adjust(left=.14,right=.912,top=.84,bottom=.24,wspace=.43)
 for j,(ax,t) in enumerate(zip(axs,'KG')):
  ax.set_title(['(a)  Bulk modulus, K','(b)  Shear modulus, G'][j],loc='left',fontweight='bold',fontsize=9,pad=7)
  ax.set_ylim(6.1,-.6)
  ax.axhline(2.75,color=grid,lw=.8)
  ax.axvline(0,color=gray,ls=(0,(3,2)),lw=.9)
  ax.set_axisbelow(True)
  ax.grid(axis='x',lw=.5,color=grid)
  ax.tick_params(axis='y',length=0,pad=5)
  ax.set_yticks([0,1,2,3.5,4.5,5.5],budgets*2)
  for i,r in enumerate(resources):
   color=[blue,red][i]
   if j==0:ax.text(-.176,1+i*3.5,r,color=color,fontsize=8.2,ha='right',va='center',weight='bold',transform=ax.get_yaxis_transform())
   for k,b in enumerate(fracs):
    y=i*3.5+k
    if external:mid,lo,hi=ext[r,b,t]
    else:
     values=dif[r,b][:,j]
     mid=values.mean()
     lo,hi=np.percentile(values,[25,75])
    audit.append([5 if external else 3,r,b,t,'paired - structure',mid,lo,hi,27])
    ax.plot([lo,hi],[y,y],lw=1.5,color=color,solid_capstyle='round')
    ax.plot([lo,hi],[y,y],'|',color=color,ms=5,mew=.95)
    ax.plot(mid,y,marker=['o','s'][i],ms=5.8,markeredgecolor='white',mew=.65,color=color)
    ax.text(1.035,y,('%.3f'%mid if external else '%.2f'%mid).replace('-','−'),color=color,va='center',ha='left',fontsize=8.1,transform=ax.get_yaxis_transform())
  ax.set_xlim((-2.12,1.05) if external else (-1.67,.65))
  ax.set_xticks(np.arange(-2 if external else -1.5,1.01 if external else .51,.5))
  ax.set_xlabel('MAE difference (GPa)',labelpad=3)
  ax.text(.993,1.05,'95% CI' if external else 'IQR',ha='right',transform=ax.transAxes,fontsize=7.6,color=gray)
  ax.text(1.036,1.05,'Mean',transform=ax.transAxes,fontsize=7.7,weight='bold')
 save(f,'external_forest' if external else 'crystal_dos_lowlabel')
# Descriptive differences of actual group means, including both incomplete arms.
f,axs=plt.subplots(1,2,figsize=(6.46,2.24))
f.subplots_adjust(left=.174,right=.99,top=.785,bottom=.34,wspace=.083)
variants=['fusion_only','align_only','distill_only','no_dropout']
M=np.zeros((2,4,6))
for j,t in enumerate('KG'):
 for i,v in enumerate(variants):
  for col,(r,b) in enumerate((r,b) for r in resources for b in fracs):
   n=arms[r,b,v]['successful_runs']
   M[j,i,col]=mae(r,b,'full_correct',t)-mae(r,b,v,t)
   audit.append([6,r,b,t,'paired - '+v,M[j,i,col],'','',n])
print('ablation range',M.min(),M.max())
cap=np.ceil(np.abs(M).max()*10)/10
cm=LinearSegmentedColormap.from_list('paired',[blue,'white',red])
for j,ax in enumerate(axs):
 im=ax.imshow(M[j],aspect='auto',cmap=cm,vmin=-cap,vmax=cap)
 ax.set_xticks(range(6),budgets*2)
 ax.set_yticks(range(4),['Fusion only','Alignment only','Distillation only','No dropout'] if not j else [])
 ax.tick_params(axis='both',length=0,pad=4)
 ax.set_title(['(a)  Bulk modulus, K','(b)  Shear modulus, G'][j],fontsize=9,fontweight='bold',loc='left',pad=19)
 for i,r in enumerate(resources): ax.text(.25+i*.5,1.045,r,transform=ax.transAxes,weight='bold',ha='center',fontsize=8)
 for x in np.arange(.5,5.6,1):ax.axvline(x,color=gray if x==2.5 else grid,lw=.8 if x==2.5 else .45)
 for y in np.arange(.5,3,1):ax.axhline(y,color=grid,lw=.45)
 for (i,k),v in np.ndenumerate(M[j]):
  lab=(f'{v:+.2f}' if abs(v)>=.005 else '0.00').replace('-','−')
  if i in [1,2] and k==3:lab+='*'
  ax.text(k,i,lab,ha='center',va='center',fontsize=7.4,color='white' if abs(v)>.71*cap else ink)
cax=f.add_axes([.355,.126,.36,.044])
cb=f.colorbar(im,cax=cax,orientation='horizontal',ticks=[-cap,0,cap])
cb.ax.tick_params(labelsize=7.3,pad=1)
f.text(.33,.145,'Full model lower',ha='right',va='center',color=blue,weight='bold',fontsize=8)
f.text(.74,.145,'Ablation lower',ha='left',va='center',color=red,weight='bold',fontsize=8)
save(f,'external_ablations')
with (W/'plotted_values.csv').open('w',newline='') as g:
 writer=csv.writer(g);writer.writerow(['figure','resource','budget','target','contrast','mean_GPa','q25_or_CI_low','q75_or_CI_high','reference_runs']);writer.writerows(audit)
f,axs=plt.subplots(1,2,figsize=(6.46,2.68))
f.subplots_adjust(left=.087,right=.985,top=.83,bottom=.26,wspace=.19)
for k,(ax,r) in enumerate(zip(axs,resources)):
 ax.axhline(0,color=gray,lw=.85);ax.axvline(0,color=gray,lw=.85)
 ax.set_ylim(-2.99,1.62);ax.set_xlim(-6.55,2.44)
 ax.set_xticks([-6,-4,-2,0,2]);ax.set_yticks([-2,-1,0,1])
 ax.set_title(['(a)  MP','(b)  AFLOW'][k],loc='left',weight='bold',fontsize=9,pad=6)
 ax.set_xlabel('Change in K MAE (GPa)',labelpad=1.5)
 if not k:ax.set_ylabel('Change in G MAE (GPa)',labelpad=1.5)
 for i,b in enumerate(fracs):
  x,y=dif[r,b].T
  ax.scatter(x,y,s=[23,19,18][i],marker=['o','^','s'][i],edgecolors='white',linewidths=.38,alpha=.79,c=[blue,red,green][i],label=budgets[i])
 x,y=np.vstack([dif[r,b] for b in fracs]).T
 assert not np.any(x*y==0)
 for u in [-1,1]:
  for v in [-1,1]:
   n=sum((x*u>0)&(y*v>0))
   print(r,u,v,n)
   if u==v==-1:assert n==46
   ax.text(.035 if u<0 else .963,.935 if v>0 else .065,str(n),ha='left' if u<0 else 'right',va='center',transform=ax.transAxes,fontsize=8.5,fontweight='bold')
f.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='upper right',bbox_to_anchor=(1,.991),frameon=False,handletextpad=.05,columnspacing=.6,fontsize=8)
save(f,'crystal_dos_target_consistency')
