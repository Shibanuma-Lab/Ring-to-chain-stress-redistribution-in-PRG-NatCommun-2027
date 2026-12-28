from pathlib import Path
from collections import Counter,defaultdict,deque
import json
import numpy as np
BASE=Path(__file__).resolve().parents[2]
masses={}; atoms={}; bonds=[]; section=None
with (BASE/'Step10-final.data').open() as f:
 for line in f:
  s=line.strip()
  if not s:continue
  if s[0].isalpha():
   section=s.split()[0]
   if section=='Angles':break
   continue
  p=s.split()
  if section=='Masses':masses[int(p[0])]=float(p[1])
  elif section=='Atoms' and (int(p[1])-1)%107==0:
   atoms[int(p[0])]=(int(p[1]),int(p[2]))
  elif section=='Bonds':
   a,b=map(int,p[2:4])
   if a in atoms and b in atoms:bonds.append((a,b))
ids=sorted(atoms); index={a:i for i,a in enumerate(ids)}
adj=defaultdict(list)
for a,b in bonds:adj[a].append(b);adj[b].append(a)
coords=np.empty((len(ids),3)); seen=set()
with (BASE/'tensile-100chains_interaction_wise.lammpstrj').open() as f:
 assert f.readline().strip()=='ITEM: TIMESTEP';step=int(f.readline());f.readline();n=int(f.readline());boxheader=f.readline().strip();box=np.array([list(map(float,f.readline().split())) for _ in range(3)]);header=f.readline().split()[2:]
 for _ in range(n):
  p=f.readline().split(maxsplit=6); a=int(p[0])
  if a in index:
   assert (int(p[1]),int(p[2]))==atoms[a]
   coords[index[a]]=list(map(float,p[3:6]));seen.add(a)
assert len(seen)==len(ids)
L=box[:,1]-box[:,0]; unwrapped=np.empty_like(coords);visited=set();components=[]
for root in ids:
 if root in visited:continue
 visited.add(root);unwrapped[index[root]]=coords[index[root]];q=deque([root]);comp=[]
 while q:
  a=q.popleft();comp.append(a)
  for b in adj[a]:
   if b in visited:continue
   d=coords[index[b]]-coords[index[a]];d-=L*np.rint(d/L)
   unwrapped[index[b]]=unwrapped[index[a]]+d;visited.add(b);q.append(b)
 components.append(comp)
max_residual=0.;max_bond=0.
for a,b in bonds:
 d=coords[index[b]]-coords[index[a]];d-=L*np.rint(d/L)
 max_residual=max(max_residual,float(np.linalg.norm(unwrapped[index[b]]-unwrapped[index[a]]-d)))
 max_bond=max(max_bond,float(np.linalg.norm(d)))
rg=[]
for comp in components:
 assert len({atoms[a][0] for a in comp})==1
 ii=[index[a] for a in comp];r=unwrapped[ii];m=np.array([masses[atoms[a][1]] for a in comp]);cm=np.average(r,axis=0,weights=m)
 rg.append(float(np.sqrt(np.sum(m*np.sum((r-cm)**2,axis=1))/m.sum())))
backbone=np.loadtxt(BASE/'peg_chain_coords_from_lammpstrj/peg_chains_frame-000000_timestep-0.data');errs=[];rgeo=[];rgb=[]
for chain in np.unique(backbone[:,0]):
 rows=backbone[backbone[:,0]==chain];ii=[index[int(a)] for a in rows[:,1]];r=rows[:,3:6];u=unwrapped[ii];errs.append(float(np.max(np.linalg.norm((r-r[0])-(u-u[0]),axis=1))))
 m=np.array([masses[int(t)] for t in rows[:,2]]);rgeo.append(float(np.sqrt(np.mean(np.sum((r-r.mean(0))**2,axis=1)))));rgb.append(float(np.sqrt(np.average(np.sum((r-np.average(r,axis=0,weights=m))**2,axis=1),weights=m))))
files=sorted((BASE/'peg_chain_coords_from_lammpstrj').glob('*.data'))
result=dict(first_frame=step,trajectory_columns=header,box_header=boxheader,peg_atoms=len(ids),peg_bonds=len(bonds),molecule_count=len(set(v[0] for v in atoms.values())),connected_components=len(components),component_sizes=dict(Counter(map(len,components))),type_counts=dict(Counter(v[1] for v in atoms.values())),mass_by_used_type={t:masses[t] for t in sorted(set(v[1] for v in atoms.values()))},max_bond_length_A=max_bond,max_bond_unwrap_closure_residual_A=max_residual,max_backbone_vs_topology_unwrap_difference_A=max(errs),initial_full_chain_mass_weighted_Rg_mean_A=float(np.mean(rg)),initial_full_chain_mass_weighted_Rg_sample_std_A=float(np.std(rg,ddof=1)),initial_backbone_Rgeo_mean_A=float(np.mean(rgeo)),initial_backbone_mass_weighted_Rg_mean_A=float(np.mean(rgb)),compact_frame_count=len(files),last_compact_frame=files[-1].name)
print(json.dumps(result,indent=2));Path(__file__).with_name('input_audit.json').write_text(json.dumps(result,indent=2)+'\n')
