// Label-blind bounded strictly-ordered simple directed physical-TX cycles.
// Each cycle is rooted at the focal account but its earliest event may be any
// edge in the rooted traversal (one cyclic timestamp wrap is permitted).
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
template<class T> vector<T> load(const string&p){ifstream f(p,ios::binary|ios::ate);if(!f)throw runtime_error("cannot read "+p);auto n=f.tellg();if(n%sizeof(T))throw runtime_error("bad file size");vector<T> v(size_t(n)/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n);if(!f)throw runtime_error("read failed");return v;}
struct Agg {uint64_t count=0;int bestspan=numeric_limits<int>::max();array<int64_t,7> tx{};array<uint32_t,7> nodes{};array<int32_t,7> mins{};unordered_set<string> variants;bool missing_owner=false;};
struct Search {
 const vector<uint64_t>&off;const vector<uint32_t>&dst;const vector<int32_t>&minute;const vector<int64_t>&tx;const vector<uint32_t>&owner;uint64_t budget,pathcap,visited=0,total=0;bool stopped=false,ties=false;uint32_t root;array<uint32_t,8> nodes{};array<int32_t,7> times{};array<int64_t,7> tids{};array<Agg,8> a{};unordered_set<int64_t> witness;
 Search(const vector<uint64_t>&o,const vector<uint32_t>&d,const vector<int32_t>&m,const vector<int64_t>&t,const vector<uint32_t>&e,uint32_t r,uint64_t b,uint64_t p):off(o),dst(d),minute(m),tx(t),owner(e),budget(b),pathcap(p),root(r){nodes[0]=r;}
 string variant(int h){unordered_map<uint32_t,int> enc;int next=1;ostringstream s;s<<h<<":";for(int i=0;i<h;i++){auto v=owner[nodes[i]];if(v==0){a[h].missing_owner=true;return "";}if(!enc.count(v))enc[v]=next++;s<<enc[v]<<",";}s<<":";vector<int32_t> sorted(times.begin(),times.begin()+h);sort(sorted.begin(),sorted.end());for(int i=0;i<h;i++)s<<(lower_bound(sorted.begin(),sorted.end(),times[i])-sorted.begin())<<",";return s.str();}
 void add(int h){auto &x=a[h];x.count++;total++;for(int i=0;i<h;i++)witness.insert(tids[i]);auto mm=minmax_element(times.begin(),times.begin()+h);int span=*mm.second-*mm.first;if(span<x.bestspan){x.bestspan=span;for(int i=0;i<h;i++){x.tx[i]=tids[i];x.nodes[i]=nodes[i];x.mins[i]=times[i];}}auto v=variant(h);if(!v.empty())x.variants.insert(v);if(total>=pathcap)stopped=true;}
 void go(uint32_t current,int depth,int drops){if(stopped)return;for(uint64_t i=off[current];i<off[current+1];i++){
  if(++visited>budget){stopped=true;return;}uint32_t next=dst[i];int32_t tm=minute[i];if(next==current)continue;
  bool equal=false;for(int j=0;j<depth;j++)if(times[j]==tm){equal=true;break;}if(equal){ties=true;continue;}
  int nd=drops;if(depth){if(tm<times[depth-1]){if(drops)continue;nd=1;if(tm>=times[0])continue;}else if(drops&&tm>=times[0])continue;}
  int h=depth+1;if(next==root){if(h>=2){if(nd==0&&tm<=times[0])continue;if(nd==1&&tm>=times[0])continue;times[depth]=tm;tids[depth]=tx[i];add(h);}if(stopped)return;continue;}
  if(h>=7)continue;bool repeated=false;for(int j=0;j<=depth;j++)if(nodes[j]==next){repeated=true;break;}if(repeated)continue;
  nodes[h]=next;times[depth]=tm;tids[depth]=tx[i];go(next,h,nd);if(stopped)return;
 }}
};
int main(int argc,char**argv){try{if(argc!=8&&argc!=9){cerr<<"usage offsets targets minutes txids owners roots output [test_budget]\n";return 2;}uint64_t budget=argc==9?stoull(argv[8]):2000000;auto off=load<uint64_t>(argv[1]);auto dst=load<uint32_t>(argv[2]);auto mins=load<int32_t>(argv[3]);auto tx=load<int64_t>(argv[4]);auto owner=load<uint32_t>(argv[5]);auto roots=load<uint32_t>(argv[6]);if(dst.size()!=mins.size()||dst.size()!=tx.size()||owner.size()+1!=off.size()||off.back()!=dst.size())throw runtime_error("shape mismatch");ofstream out(argv[7]);if(!out)throw runtime_error("output error");
 for(auto root:roots){if(root>=owner.size())throw runtime_error("bad root");Search s(off,dst,mins,tx,owner,root,budget,10000);s.go(root,0,0);out<<"{\"root\":"<<root<<",\"visited\":"<<s.visited<<",\"complete\":"<<(s.stopped?"false":"true")<<",\"same_minute_candidates_skipped\":"<<(s.ties?"true":"false")<<",\"total_paths_lower_bound\":"<<s.total<<",\"hops\":[";
 for(int h=2;h<=7;h++){if(h>2)out<<",";auto &a=s.a[h];out<<"{\"hop\":"<<h<<",\"count_lower_bound\":"<<a.count<<",\"known_variant_lower_bound\":"<<a.variants.size()<<",\"owner_missing\":"<<(a.missing_owner?"true":"false")<<",\"best_span_minutes\":";if(a.count)out<<a.bestspan;else out<<"null";out<<",\"best_txids\":[";for(int i=0;i<(a.count?h:0);i++){if(i)out<<",";out<<a.tx[i];}out<<"],\"best_nodes\":[";for(int i=0;i<(a.count?h:0);i++){if(i)out<<",";out<<a.nodes[i];}out<<"],\"best_minutes\":[";for(int i=0;i<(a.count?h:0);i++){if(i)out<<",";out<<a.mins[i];}out<<"]}";}
 out<<"],\"observed_cycle_txids\":[";vector<int64_t> ids(s.witness.begin(),s.witness.end());sort(ids.begin(),ids.end());for(size_t i=0;i<ids.size();i++){if(i)out<<",";out<<ids[i];}out<<"]}\n";out.flush();if(!out)throw runtime_error("write failed");}
 return 0;}catch(const exception&e){cerr<<e.what()<<"\n";return 1;}}
