"""Per-chain normalization of validated atomistic backbone path lengths."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]
def csv(d,name):d.to_csv(OUT/name,index=False,float_format='%.12g')
def save(fig,name):
 fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
d=pd.read_csv(BASE/'chain_structure_from_extracted/chain_metrics.csv').rename(columns={'mol_id':'chain_id','Lc':'Lc_A'})
assert len(d)==40100 and not d.duplicated(['timestep','chain_id']).any()
assert np.array_equal(np.sort(d.timestep.unique()),np.arange(0,200001,500))
assert d.groupby('timestep').chain_id.nunique().eq(100).all()
initial=d[d.timestep.eq(0)].set_index('chain_id').Lc_A
assert len(initial)==100 and (initial>0).all()
d['Lc0_A']=d.chain_id.map(initial)
d['engineering_strain']=d.timestep/100000
d['delta_Lc_A']=d.Lc_A-d.Lc0_A
d['epsilon_Lc']=d.delta_Lc_A/d.Lc0_A
d['epsilon_Lc_percent']=100*d.epsilon_Lc
d['molecule_id']=1+107*(d.chain_id-1)
assert d.loc[d.timestep.eq(0),'epsilon_Lc'].eq(0).all()
assert np.isfinite(d.epsilon_Lc).all()
csv(d[['frame_index','timestep','engineering_strain','chain_id','molecule_id','n_atoms','Lc_A','Lc0_A','delta_Lc_A','epsilon_Lc','epsilon_Lc_percent']],'chain_relative_backbone_path.csv')
s=d.groupby('timestep').agg(engineering_strain=('engineering_strain','first'),n_chains=('chain_id','size'),Lc_mean_A=('Lc_A','mean'),epsilon_Lc_mean=('epsilon_Lc','mean'),epsilon_Lc_std_sample=('epsilon_Lc','std'),epsilon_Lc_std_population=('epsilon_Lc',lambda a:np.std(a,ddof=0)),epsilon_Lc_min=('epsilon_Lc','min'),epsilon_Lc_max=('epsilon_Lc','max'),n_chains_negative=('epsilon_Lc',lambda a:int((a<0).sum()))).reset_index()
for col in ['mean','std_sample','std_population','min','max']:s['epsilon_Lc_'+col+'_percent']=s['epsilon_Lc_'+col]*100
s['old_ratio_of_mean_lengths']=s.Lc_mean_A/initial.mean()-1
s['new_minus_old_mean']=s.epsilon_Lc_mean-s.old_ratio_of_mean_lengths
stress=pd.read_csv(BASE/'interaction_component_eng_stress_from_lammpstrj.csv')[['Timestep','Strain','PEG_eng_stress']].rename(columns={'Timestep':'timestep','PEG_eng_stress':'PEG_engineering_stress_MPa'})
assert np.array_equal(stress.timestep, s.timestep)
s=s.merge(stress,on='timestep',validate='one_to_one');assert np.allclose(s.engineering_strain,s.Strain);s=s.drop(columns='Strain')
assert s.loc[s.timestep.eq(0),'epsilon_Lc_std_sample'].iloc[0]==0
csv(s,'strain_summary.csv')
# Continuous two-line least-squares model with a freely optimized breakpoint.
def fit_piecewise(x,y):
 def evaluate(b):
  A=np.column_stack([np.ones_like(x),x,np.maximum(x-b,0)]);coef=np.linalg.lstsq(A,y,rcond=None)[0];return float(np.sum((A@coef-y)**2)),coef
 grid=np.linspace(x[2],x[-3],1001);i=int(np.argmin([evaluate(b)[0] for b in grid]));res=minimize_scalar(lambda b:evaluate(b)[0],bounds=(grid[max(0,i-1)],grid[min(len(grid)-1,i+1)]),method='bounded',options={'xatol':1e-12});sse,c=evaluate(res.x)
 return dict(breakpoint=float(res.x),intercept=float(c[0]),slope_before=float(c[1]),slope_change=float(c[2]),slope_after=float(c[1]+c[2]),SSE=sse,R2=float(1-sse/np.sum((y-y.mean())**2)))
def predict(f,x):return f['intercept']+f['slope_before']*x+f['slope_change']*np.maximum(x-f['breakpoint'],0)
fits={};curves=[]
for end in [2.0]:
 sub=s[(s.engineering_strain>=.4-1e-12)&(s.engineering_strain<=end+1e-12)];x=sub.engineering_strain.to_numpy();y=sub.epsilon_Lc_mean.to_numpy();z=sub.PEG_engineering_stress_MPa.to_numpy()
 fy=fit_piecewise(x,y);fz=fit_piecewise(x,z);coef=np.polyfit(y,z,1);pred=np.polyval(coef,y)
 fits[str(end)]={'strain_min':.4,'strain_max':end,'n_points':len(x),'epsilon_Lc_piecewise':fy,'PEG_stress_piecewise':fz,'stress_vs_epsilon_Lc_linear':dict(slope_MPa_per_unit_relative_change=float(coef[0]),intercept_MPa=float(coef[1]),R2=float(1-np.sum((z-pred)**2)/np.sum((z-z.mean())**2)))}
 curves.append(pd.DataFrame(dict(fit_strain_max=end,engineering_strain=x,epsilon_Lc_mean=y,epsilon_Lc_fitted=predict(fy,x),PEG_stress_MPa=z,PEG_stress_piecewise_fitted_MPa=predict(fz,x),PEG_stress_linear_fitted_MPa=pred)))
(OUT/'fit_results.json').write_text(json.dumps(fits,indent=2)+'\n');csv(pd.concat(curves),'fit_predictions.csv')
h=d.groupby('chain_id').agg(Lc0_A=('Lc0_A','first'),minimum_relative_percent=('epsilon_Lc_percent','min'),maximum_relative_percent=('epsilon_Lc_percent','max')).reset_index()
for step in [150000,200000]:h=h.merge(d[d.timestep.eq(step)][['chain_id','epsilon_Lc_percent']].rename(columns={'epsilon_Lc_percent':f'relative_percent_at_strain_{step/100000:.2f}'}),on='chain_id',validate='one_to_one')
csv(h,'individual_chain_extrema.csv')
last=d[d.timestep.eq(200000)];high=int(last.loc[last.epsilon_Lc.idxmax(),'chain_id']);low=int(last.loc[last.epsilon_Lc.idxmin(),'chain_id']);flat=int(last.loc[last.epsilon_Lc.abs().idxmin(),'chain_id'])
csv(d[d.chain_id.isin([high,low,flat])][['timestep','engineering_strain','chain_id','Lc_A','Lc0_A','epsilon_Lc','epsilon_Lc_percent']],'representative_chain_histories.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False})
x=s.engineering_strain.to_numpy();y=s.epsilon_Lc_mean_percent.to_numpy();sd=s.epsilon_Lc_std_sample_percent.to_numpy();mask=x<=2+1e-12
fig,ax=plt.subplots(figsize=(7,4.5));ax.fill_between(x[mask],(y-sd)[mask],(y+sd)[mask],color='#187e9e',alpha=.2,label='Across-chain sample SD');ax.plot(x[mask],y[mask],color='#187e9e',label='Mean of individual relative changes');ax.axhline(0,color='0.5',lw=.7);ax.axvline(1.5,color='0.4',ls=':',label='Regime II–III boundary');ax.set(xlabel='Engineering strain',ylabel='Relative backbone path-length change (%)',title='Fig. 13(b)');ax.legend(frameon=False,fontsize=8);save(fig,'fig13b_relative_backbone_path')
f= fits['2.0'];fig,axes=plt.subplots(1,2,figsize=(12,4.7));ax=axes[0];right=ax.twinx();xx=np.linspace(.4,2,500)
ax.plot(x[mask],y[mask],color='#187e9e',lw=1.5,label='Mean relative change');ax.plot(xx,predict(f['epsilon_Lc_piecewise'],xx)*100,'--',color='#10445e',label=f"Path fit: break = {f['epsilon_Lc_piecewise']['breakpoint']:.4f}")
right.plot(x[mask],s.PEG_engineering_stress_MPa.to_numpy()[mask],color='#cb7631',lw=1.3,label='PEG engineering stress');right.plot(xx,predict(f['PEG_stress_piecewise'],xx),'--',color='#804319',label=f"Stress fit: break = {f['PEG_stress_piecewise']['breakpoint']:.4f}")
for metric,col in [('epsilon_Lc_piecewise','#187e9e'),('PEG_stress_piecewise','#cb7631')]:ax.axvline(f[metric]['breakpoint'],color=col,ls='--',lw=.8,alpha=.65)
ax.axvline(1.5,color='black',ls=':',label='Regime boundary = 1.50');ax.set(xlabel='Engineering strain',ylabel='Relative path-length change (%)',title='(a)');right.set_ylabel('PEG engineering stress (MPa)');handles,labels=ax.get_legend_handles_labels();h2,l2=right.get_legend_handles_labels();ax.legend(handles+h2,labels+l2,frameon=False,fontsize=7,loc='upper left')
ax=axes[1];zz=s.PEG_engineering_stress_MPa.to_numpy();sel=(x>=.4-1e-12)&mask
ax.scatter(y[mask & ~sel],zz[mask & ~sel],s=9,color='0.75',label='Strain < 0.40');ax.scatter(y[sel],zz[sel],s=9,color='#187e9e',label='Strain 0.40–2.00');line=f['stress_vs_epsilon_Lc_linear'];yy=np.linspace(y[sel].min(),y[sel].max(),200);ax.plot(yy,line['intercept_MPa']+line['slope_MPa_per_unit_relative_change']*yy/100,color='#cb7631',label=f"Linear fit: $R^2$ = {line['R2']:.6f}");b=s.loc[s.timestep.eq(150000)].iloc[0];ax.scatter([b.epsilon_Lc_mean_percent],[b.PEG_engineering_stress_MPa],marker='*',s=150,color='#ba2444',zorder=5,label='Strain = 1.50');ax.set(xlabel='Mean relative path-length change (%)',ylabel='PEG engineering stress (MPa)',title='(b)');ax.legend(frameon=False,fontsize=8);save(fig,'fig14_backbone_path_and_stress')
fig,axes=plt.subplots(1,2,figsize=(11,4.5));ax=axes[0]
for c,g in d.groupby('chain_id'):ax.plot(g.engineering_strain,g.epsilon_Lc_percent,color='0.5',alpha=.15,lw=.7)
for c,label,color in [(high,'Largest increase at strain 2.00','#c76a28'),(flat,'Closest to zero at strain 2.00','#187e9e'),(low,'Largest decrease at strain 2.00','#a52352')]:
 g=d[d.chain_id.eq(c)];ax.plot(g.engineering_strain,g.epsilon_Lc_percent,color=color,label=f'Chain {c}: {label}');axes[1].plot(g.engineering_strain,g.epsilon_Lc_percent,color=color,label=f'Chain {c}')
for ax in axes:ax.axhline(0,color='black',lw=.7);ax.axvline(1.5,color='0.4',ls=':');ax.set(xlabel='Engineering strain',ylabel='Relative path-length change (%)');ax.legend(frameon=False,fontsize=7)
axes[0].set_title('All chains and selected histories');axes[1].set_ylim(-.3,.3);axes[1].set_title('Zoom near zero (larger values clipped)');save(fig,'individual_chain_histories')
validation=dict(n_frames=len(s),n_chains=100,n_chain_frame_values=len(d),initial_relative_change_exactly_zero=True,initial_relative_SD_exactly_zero=True,max_new_vs_old_mean_absolute_difference=float(s.new_minus_old_mean.abs().max()),representative_chain_ids=dict(largest_increase_at_2=high,closest_to_zero_at_2=flat,largest_decrease_at_2=low),global_min_relative_percent=float(d.epsilon_Lc_percent.min()),global_max_relative_percent=float(d.epsilon_Lc_percent.max()))
(OUT/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps(fits,indent=2));print(json.dumps(validation,indent=2));print(s[s.timestep.isin([0,150000,200000])][['engineering_strain','epsilon_Lc_mean_percent','epsilon_Lc_std_sample_percent','epsilon_Lc_min_percent','epsilon_Lc_max_percent','n_chains_negative']].to_string(index=False))
