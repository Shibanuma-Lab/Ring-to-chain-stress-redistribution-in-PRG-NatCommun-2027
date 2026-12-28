// Full PEG molecule mass-weighted Rg; orthorhombic periodic cells.
// Build: g++ -O3 -std=c++17 recalculate_rg.cpp -o recalculate_rg
// Run: ./recalculate_rg BASE_DIRECTORY OUTPUT_DIRECTORY [MAX_FRAMES]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using V=array<double,3>;
struct Atom {int id,mol,type; double mass;};
void require(bool b,const string&s){if(!b)throw runtime_error(s);}
long integer(const char*&p){char*q;long v=strtol(p,&q,10);require(q!=p,"Invalid integer");p=q;return v;}
double number(const char*&p){char*q;double v=strtod(p,&q);require(q!=p && isfinite(v),"Invalid number");p=q;return v;}
int main(int argc,char**argv){try{
 require(argc>=3,"Arguments: BASE OUTPUT [MAX_FRAMES]");string base=argv[1],out=argv[2];int limit=argc>3?atoi(argv[3]):1000000;
 vector<Atom>a; vector<int>lookup(4000000,-1);vector<pair<int,int>>edges;vector<double>mass(1000);string line,section;ifstream data(base+"/Step10-final.data");require(bool(data),"Missing data file");
 while(getline(data,line)){
  auto k=line.find_first_not_of(" \t\r");if(k==string::npos)continue;
  if(isalpha(line[k])){istringstream s(line.substr(k));s>>section;if(section=="Angles")break;continue;}
  const char*p=line.c_str();
  if(section=="Masses"){int t=integer(p);mass.at(t)=number(p);}
  else if(section=="Atoms") {int id=integer(p),mol=integer(p),type=integer(p);if((mol-1)%107==0){require(id<(int)lookup.size(),"ID too large");lookup[id]=a.size();a.push_back({id,mol,type,mass.at(type)});}}
  else if(section=="Bonds"){integer(p);integer(p);int x=integer(p),y=integer(p);if(lookup.at(x)>=0 && lookup.at(y)>=0)edges.push_back({lookup[x],lookup[y]});}
 }
 require(a.size()==516000,"Unexpected PEG atom count");vector<vector<int>>adj(a.size());
 for(auto [i,j]:edges){require(a[i].mol==a[j].mol,"Intermolecular PEG bond");adj[i].push_back(j);adj[j].push_back(i);}
 vector<int>parent(a.size(),-2),order;vector<vector<int>>chains(100);vector<double>cmass(100);
 for(int i=0;i<(int)a.size();i++){int c=(a[i].mol-1)/107;require(c>=0 && c<100 && a[i].mass>0,"Invalid atom metadata");chains[c].push_back(i);cmass[c]+=a[i].mass;}
 for(int c=0;c<100;c++){
  require(chains[c].size()==5160,"Chain atom count mismatch");int root=*min_element(chains[c].begin(),chains[c].end(),[&](int i,int j){return a[i].id<a[j].id;});parent[root]=-1;vector<int>q{root};
  for(size_t k=0;k<q.size();k++){int i=q[k];order.push_back(i);for(int j:adj[i])if(parent[j]==-2){parent[j]=i;q.push_back(j);}}
  require(q.size()==chains[c].size(),"Disconnected molecule");
 }
 vector<vector<int>>bb(100);
 {ifstream f(base+"/peg_chain_coords_from_lammpstrj/peg_chains_frame-000000_timestep-0.data");while(getline(f,line)){if(line.empty()||line[0]=='#')continue;const char*p=line.c_str();int c=integer(p),id=integer(p),t=integer(p);int i=lookup.at(id);require(i>=0&&a[i].type==t,"Backbone mismatch");bb.at(c-1).push_back(i);}}
 for(auto&v:bb)require(v.size()==2184,"Backbone atom count");
 ofstream meta(out+"/topology_summary.txt");meta<<"PEG atoms: "<<a.size()<<"\nPEG bonds: "<<edges.size()<<"\nChains: 100\nAtoms per chain: 5160\nBackbone atoms per chain: 2184\n";meta.close();
 ofstream rows(out+"/rg_chain_values.csv"),qa(out+"/frame_validation.csv");rows<<setprecision(15);qa<<setprecision(15);
 rows<<"frame_index,timestep,engineering_strain,chain_id,molecule_id,n_atoms,total_mass_Da,Rg_full_mass_A,Rgeo_full_A,Rg_backbone_mass_A,Rgeo_backbone_A\n";
 qa<<"frame_index,timestep,engineering_strain,Lx_A,Ly_A,Lz_A,n_PEG_atoms,max_bond_length_A,max_unwrap_closure_residual_A,min_halfbox_margin_A\n";
 ifstream tr(base+"/tensile-100chains_interaction_wise.lammpstrj");require(bool(tr),"Missing trajectory");vector<V>r(a.size()),u(a.size());vector<int>seen(a.size(),-1);double lx0=0;long last=-1;int frame=0;auto start=chrono::steady_clock::now();
 while(frame<limit && getline(tr,line)){
  require(line=="ITEM: TIMESTEP","Unexpected frame header");getline(tr,line);long step=stol(line);require(step>last,"Non-increasing timestep");last=step;
  getline(tr,line);require(line=="ITEM: NUMBER OF ATOMS","Missing atom count");getline(tr,line);int n=stoi(line);require(n==3293200,"Unexpected atom count");
  getline(tr,line);require(line=="ITEM: BOX BOUNDS pp pp pp","Only orthorhombic periodic boxes supported");V L;for(int d=0;d<3;d++){getline(tr,line);const char*p=line.c_str();double lo=number(p);L[d]=number(p)-lo;require(L[d]>0,"Invalid box length");}
  if(frame==0){require(step==0,"First timestep must be zero");lx0=L[0];}double strain=L[0]/lx0-1;
  getline(tr,line);require(line.rfind("ITEM: ATOMS id mol type x y z ",0)==0,"Unexpected atom columns");int count=0;
  for(int k=0;k<n;k++){
   require(bool(getline(tr,line)),"Truncated frame");const char*p=line.c_str();int id=integer(p);require(id>0 && id<(int)lookup.size(),"Invalid atom ID");int i=lookup[id];if(i<0)continue;
   require(seen[i]!=frame,"Duplicate PEG atom");seen[i]=frame;count++;
   int mol=integer(p),type=integer(p);require(mol==a[i].mol && type==a[i].type,"Changed atom mapping");for(int d=0;d<3;d++)r[i][d]=number(p);
  }
  require(count==(int)a.size(),"Missing PEG atoms");
  for(int i:order){int j=parent[i];for(int d=0;d<3;d++){if(j<0)u[i][d]=0;else{double dx=r[i][d]-r[j][d];dx-=L[d]*nearbyint(dx/L[d]);u[i][d]=u[j][d]+dx;}}}
  double maxbond=0,maxres=0,margin=1e100;
  for(auto [i,j]:edges){double b2=0,e2=0;for(int d=0;d<3;d++){double dx=r[j][d]-r[i][d];dx-=L[d]*nearbyint(dx/L[d]);b2+=dx*dx;double e=u[j][d]-u[i][d]-dx;e2+=e*e;margin=min(margin,L[d]/2-abs(dx));}maxbond=max(maxbond,sqrt(b2));maxres=max(maxres,sqrt(e2));}
  require(maxres<1e-7,"Inconsistent periodic unwrapping");require(maxbond<3.0 && margin>0,"Suspicious bond geometry");
  for(int c=0;c<100;c++){
   auto calc=[&](const vector<int>&idx,bool weighted){V center{0,0,0};double msum=0;for(int i:idx){double w=weighted?a[i].mass:1;msum+=w;for(int d=0;d<3;d++)center[d]+=w*u[i][d];}for(double&x:center)x/=msum;double sum=0;for(int i:idx){double s=0;for(int d=0;d<3;d++)s+=pow(u[i][d]-center[d],2);sum+=(weighted?a[i].mass:1)*s;}return sqrt(sum/msum);};
   rows<<frame<<','<<step<<','<<strain<<','<<c+1<<','<<1+107*c<<",5160,"<<cmass[c]<<','<<calc(chains[c],true)<<','<<calc(chains[c],false)<<','<<calc(bb[c],true)<<','<<calc(bb[c],false)<<'\n';
  }
  qa<<frame<<','<<step<<','<<strain<<','<<L[0]<<','<<L[1]<<','<<L[2]<<','<<count<<','<<maxbond<<','<<maxres<<','<<margin<<'\n';rows.flush();qa.flush();
  frame++;if(frame%10==0||frame==1)cout<<"frames="<<frame<<" timestep="<<step<<" strain="<<strain<<" elapsed_s="<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<endl;
 }
 cout<<"COMPLETE frames="<<frame<<endl;return 0;
 }catch(const exception&e){cerr<<"ERROR: "<<e.what()<<endl;return 1;}}
