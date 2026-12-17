#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <limits>
#include <omp.h>
using namespace std;
struct Model{vector<uint32_t> g;vector<uint8_t> y,e;};
struct Pair{double ap,hit;};
uint64_t splitmix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
Pair metric(const Model &m,const vector<uint32_t>& weights,uint32_t k){uint64_t total=0,pos=0,prev=0,hit=0;double sum=0;size_t n=m.g.size();for(size_t i=0;i<n;i++){uint32_t w=weights[m.g[i]];if(total<k&&m.y[i])hit+=min<uint64_t>(w,k-total);total+=w;pos+=uint64_t(w)*m.y[i];if(m.e[i]){uint64_t delta=pos-prev;if(delta&&total)sum+=(double)delta*pos/total;prev=pos;}}if(pos==0||total<k)return {numeric_limits<double>::quiet_NaN(),numeric_limits<double>::quiet_NaN()};return {sum/pos,(double)hit};}
int main(int argc,char** argv){if(argc!=4)return 2;ifstream f(argv[1],ios::binary);uint32_t n,ng,m,k,reps;uint64_t seed;f.read((char*)&n,4);f.read((char*)&ng,4);f.read((char*)&m,4);f.read((char*)&k,4);f.read((char*)&reps,4);f.read((char*)&seed,8);if(!f||!n||!ng||m<2||m>4||k>n)return 3;vector<Model> models(m);for(auto &x:models){x.g.resize(n);x.y.resize(n);x.e.resize(n);f.read((char*)x.g.data(),n*4);f.read((char*)x.y.data(),n);f.read((char*)x.e.data(),n);if(!f)return 4;}vector<vector<Pair>> out(reps+1,vector<Pair>(m));
#pragma omp parallel for schedule(dynamic)
for(int r=0;r<=int(reps);r++){vector<uint32_t>w(ng,0);if(r==0)fill(w.begin(),w.end(),1);else{mt19937_64 rng(splitmix(seed+r));uniform_int_distribution<uint32_t>d(0,ng-1);for(uint32_t j=0;j<ng;j++)w[d(rng)]++;}for(uint32_t j=0;j<m;j++)out[r][j]=metric(models[j],w,k);}
ofstream o(argv[2]);o.precision(17);for(uint32_t r=0;r<=reps;r++){o<<r;for(auto v:out[r])o<<','<<v.ap<<','<<v.hit;o<<'\n';}cout<<"n="<<n<<" groups="<<ng<<" models="<<m<<" reps="<<reps<<" threads="<<omp_get_max_threads()<<"\n";}
