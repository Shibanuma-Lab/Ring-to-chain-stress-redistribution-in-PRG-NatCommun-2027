"""Validate completed full-molecule Rg calculation and create comparisons/figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]
df=pd.read_csv(OUT/'rg_chain_values.csv')
qa=pd.read_csv(OUT/'frame_validation.csv')
old=pd.read_csv(BASE/'chain_structure_from_extracted/chain_metrics.csv')
assert 'COMPLETE frames=401' in (OUT/'recalculation.log').read_text()
assert len(df)==40100 and len(qa)==401
assert np.array_equal(qa.timestep.to_numpy(),np.arange(0,200001,500))
assert df.groupby('timestep').size().eq(100).all()
assert not df.duplicated(['timestep','chain_id']).any()
assert np.isfinite(df.select_dtypes('number').to_numpy()).all()
assert qa.max_unwrap_closure_residual_A.max()<1e-7
assert qa.n_PEG_atoms.eq(516000).all()
assert np.allclose(qa.engineering_strain,qa.timestep/100000,atol=1e-12)
# The old CSV field mol_id contains sequential chain IDs, not LAMMPS molecule IDs.
old=old[['timestep','mol_id','Rg']].rename(columns={'mol_id':'chain_id','Rg':'Rgeo_old_csv_A'})
df=df.merge(old,on=['timestep','chain_id'],validate='one_to_one',how='left')
assert df.Rgeo_old_csv_A.notna().all()
old_error=float((df.Rgeo_backbone_A-df.Rgeo_old_csv_A).abs().max())
assert old_error<6e-7,old_error
# Independent Python audit previously computed the full first frame using BFS.
audit=json.loads((OUT/'input_audit.json').read_text())
assert abs(df.loc[df.timestep.eq(0),'Rg_full_mass_A'].mean()-audit['initial_full_chain_mass_weighted_Rg_mean_A'])<1e-8
for name,col in [('full_vs_old','Rg_full_mass_A'),('backbone_mass_vs_old','Rg_backbone_mass_A')]:
 df[name+'_difference_A']=df[col]-df.Rgeo_old_csv_A
 df[name+'_difference_percent']=100*(df[col]/df.Rgeo_old_csv_A-1)
df.to_csv(OUT/'rg_chain_values_with_comparison.csv',index=False,float_format='%.12g')
metrics=['Rg_full_mass_A','Rgeo_full_A','Rg_backbone_mass_A','Rgeo_backbone_A','Rgeo_old_csv_A']
records=[]
for t,g in df.groupby('timestep',sort=True):
 row=dict(frame_index=int(g.frame_index.iloc[0]),timestep=int(t),engineering_strain=float(g.engineering_strain.iloc[0]),n_chains=len(g))
 for col in metrics:
  row[col+'_mean']=g[col].mean();row[col+'_std_sample']=g[col].std(ddof=1);row[col+'_std_population']=g[col].std(ddof=0)
 row['full_vs_old_mean_difference_A']=g.Rg_full_mass_A.mean()-g.Rgeo_old_csv_A.mean()
 row['full_vs_old_mean_difference_percent']=100*(g.Rg_full_mass_A.mean()/g.Rgeo_old_csv_A.mean()-1)
 records.append(row)
s=pd.DataFrame(records);s.to_csv(OUT/'rg_strain_summary.csv',index=False,float_format='%.12g')
selected=s.loc[np.isclose(s.engineering_strain.to_numpy()[:,None],[0,.4,1,1.4,1.5,1.6,2]).any(axis=1)]
selected.to_csv(OUT/'rg_selected_strains.csv',index=False,float_format='%.12g')
x=s.engineering_strain.to_numpy();new=s.Rg_full_mass_A_mean.to_numpy();prev=s.Rgeo_old_csv_A_mean.to_numpy()
# Descriptive local OLS slopes, not an inferential breakpoint significance test.
slopes=[]
for lo,hi in [(0,.4),(.4,1.5),(1.5,2),(1.3,1.5),(1.5,1.7),(1.4,1.5),(1.5,1.6)]:
 mask=(x>=lo-1e-10)&(x<=hi+1e-10)
 for label,y in [('full_mass_Rg',new),('old_backbone_Rgeo',prev)]:
  coef=np.polyfit(x[mask],y[mask],1);pred=np.polyval(coef,x[mask]);r2=1-np.sum((y[mask]-pred)**2)/np.sum((y[mask]-y[mask].mean())**2)
  slopes.append(dict(metric=label,strain_start=lo,strain_end=hi,n_points=int(mask.sum()),slope_A_per_strain=coef[0],intercept_A=coef[1],R_squared=r2,normalized_slope_per_strain=coef[0]/y[0]))
pd.DataFrame(slopes).to_csv(OUT/'rg_local_slopes.csv',index=False,float_format='%.12g')
comparison=dict(n_frames=len(s),n_chains=100,n_chain_frame_values=len(df),strain_min=float(x.min()),strain_max=float(x.max()),max_old_reproduction_error_A=old_error,max_unwrap_closure_residual_A=float(qa.max_unwrap_closure_residual_A.max()),max_bond_length_A=float(qa.max_bond_length_A.max()),mean_curve_Pearson_r=float(np.corrcoef(new,prev)[0,1]),mean_relative_difference_percent_min=float(s.full_vs_old_mean_difference_percent.min()),mean_relative_difference_percent_max=float(s.full_vs_old_mean_difference_percent.max()),max_normalized_mean_curve_difference=float(np.max(np.abs(new/new[0]-prev/prev[0]))),new_negative_mean_increments=int(np.sum(np.diff(new)<0)),old_negative_mean_increments=int(np.sum(np.diff(prev)<0)))
(OUT/'comparison_metrics.json').write_text(json.dumps(comparison,indent=2)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
def save(fig,name):
 fig.savefig(OUT/(name+'.png'),bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def boundary(ax):ax.axvline(1.5,color='0.4',ls=':',lw=1.3,label='Regime II–III boundary')
fig,ax=plt.subplots(figsize=(7,4.5));sd=s.Rg_full_mass_A_std_sample.to_numpy();ax.fill_between(x,new-sd,new+sd,color='#177c9c',alpha=.2,label='Across-chain sample SD');ax.plot(x,new,color='#177c9c',lw=2,label='Full-molecule mass-weighted $R_g$');boundary(ax);ax.set(xlabel='Engineering strain',ylabel='$R_g$ (Å)');ax.legend(frameon=False);save(fig,'rg_full_molecule_mean_sd')
fig,axes=plt.subplots(2,2,figsize=(11,8));ax=axes[0,0]
ax.plot(x,new,label='Full-molecule mass-weighted $R_g$',color='#177c9c');ax.plot(x,prev,label='Backbone $R_{geo}$',color='#c76a28');boundary(ax);ax.set(ylabel='Mean radius (Å)');ax.legend(frameon=False,fontsize=8)
ax=axes[0,1];ax.plot(x,new/new[0],label='Full PEG, mass weighted',color='#177c9c');ax.plot(x,prev/prev[0],ls='--',label='Backbone, equal weights',color='#c76a28');boundary(ax);ax.set(ylabel='Mean radius / initial mean');ax.legend(frameon=False,fontsize=8)
ax=axes[1,0];ax.plot(x,s.full_vs_old_mean_difference_percent,color='#177c9c');boundary(ax);ax.set(ylabel='Difference in means (%)',xlabel='Engineering strain')
ax=axes[1,1];ax.plot(x,s.Rg_full_mass_A_std_sample,label='Full PEG, mass weighted',color='#177c9c');ax.plot(x,s.Rgeo_old_csv_A_std_sample,label='Backbone, equal weights',color='#c76a28');boundary(ax);ax.set(ylabel='Across-chain sample SD (Å)',xlabel='Engineering strain');ax.legend(frameon=False,fontsize=8)
fig.tight_layout();save(fig,'rg_comparison')
fig,ax=plt.subplots(figsize=(7,4.5));
for c,g in df.groupby('chain_id'):ax.plot(g.engineering_strain,g.Rg_full_mass_A,color='#177c9c',alpha=.12,lw=.65)
ax.plot(x,new,color='black',lw=2,label='Mean of 100 chains');boundary(ax);ax.set(xlabel='Engineering strain',ylabel='Full-molecule $R_g$ (Å)');ax.legend(frameon=False);save(fig,'rg_individual_chains')
fig,axes=plt.subplots(1,2,figsize=(10,4));mask=(x>=1.25)&(x<=1.75)
for ax,normalize in zip(axes,[False,True]):
 ax.plot(x[mask],new[mask]/(new[0] if normalize else 1),label='Full PEG, mass weighted',color='#177c9c');ax.plot(x[mask],prev[mask]/(prev[0] if normalize else 1),label='Backbone, equal weights',color='#c76a28',ls='--');boundary(ax);ax.set(xlabel='Engineering strain',ylabel='Radius / initial mean' if normalize else 'Mean radius (Å)');ax.legend(frameon=False,fontsize=8)
fig.tight_layout();save(fig,'rg_boundary_comparison')
print(json.dumps(comparison,indent=2));print(selected[['engineering_strain','Rg_full_mass_A_mean','Rg_full_mass_A_std_sample','Rgeo_old_csv_A_mean']].to_string(index=False));print(pd.DataFrame(slopes).to_string(index=False))
