"""Batched implementation of the strict FIFO sampler in history.py."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct, hashlib, os, subprocess, tempfile
import numpy as np
from .data import check

SOURCE=r"""
#include <algorithm>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#define EX __declspec(dllexport)
#else
#define EX
#endif
struct Node {
    int last=-100000, num=0, next=0;
    std::vector<int> v;
    void add(int x,int t,int k) {
        if (num<k) {v.push_back(x);num++;}
        else {v[next]=x;if(++next==k)next=0;}
        last=t;
    }
};
extern "C" EX int history(const int* ev,int ne,const int* rows,int nr,const int* c,int nc,int k,int* h,int* last) {
  try {
    const int *u=ev,*v=ev+ne,*t=ev+2*ne;
    std::vector<Node> g;
    int cursor=0;
    for(int i=0;i<nr;++i) {
        int r=rows?rows[i]:i;
        if(r<0||r>=ne||(rows&&i&&rows[i-1]>=r))return -1;
        while(cursor<r && t[cursor]<t[r]) {
            int a=u[cursor], b=v[cursor], when=t[cursor++];
            if(a<=0||b<=0)return -2;
            if(size_t(std::max(a,b))>=g.size())g.resize(size_t(std::max(a,b))+1);
            g[a].add(b,when,k);g[b].add(a,when,k);
        }
        if(t[cursor]!=t[r]||(cursor && t[cursor-1]>=t[r]))return -3;
        int* out=h+size_t(i)*k;
        int count=0;
        if(size_t(u[r])<g.size()){
            const Node& a=g[u[r]];
            if(a.last>=t[r])return -4;
            count=a.num;
            if(count) {
                std::copy(a.v.begin()+a.next,a.v.end(),out);
                std::copy(a.v.begin(),a.v.begin()+a.next,out+count-a.next);
            }
        }
        std::fill(out+count,out+k,0);
        for(int j=0;j<nc;j++){
            size_t z=size_t(i)*nc+j;
            int x=c[z];
            if(x<0)return -5;
            int ts=size_t(x)<g.size()?g[x].last:-100000;
            if(ts>=t[r])return -6;
            last[z]=ts;
        }
    }
    return nr;
  } catch(...) {return -7;}
}
// The shuffled loader changes negatives every epoch. Look up their last
// incident times in original order before reading batches in shuffled order.
extern "C" EX int last_negative(const int* ev,int n,const int* neg,int* last,int capacity) {
    try {
        std::vector<int> seen(size_t(capacity)+1,-100000);
        const int *u=ev,*v=ev+n,*t=ev+2*n;
        int p=0;
        for(int r=0;r<n;r++){
            while(p<r && t[p]<t[r]){
                if(u[p]<1 || v[p]<1 || u[p]>capacity || v[p]>capacity)return -1;
                seen[u[p]]=seen[v[p]]=t[p];
                ++p;
            }
            if(neg[r]<1 || neg[r]>capacity)return -2;
            last[r]=seen[neg[r]];
            if(last[r]>=t[r])return -3;
        }
        return n;
    }catch(...){return -4;}
}
"""
@lru_cache(None)
def lib():
    path=Path(tempfile.gettempdir())/('recent-'+hashlib.sha256(SOURCE.encode()).hexdigest()[:12]+('.dll' if os.name=='nt' else '.so'))
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            src=Path(d)/'recent.cpp'
            src.write_text(SOURCE,'utf8')
            tmp=Path(d)/path.name
            cmd=['cl.exe','/nologo','/O2','/MD','/EHsc','/std:c++17','/LD',str(src),'/link','/OUT:'+str(tmp)] if os.name=='nt' else ['g++','-O3','-fPIC','-std=c++17','-shared',str(src),'-o',str(tmp)]
            subprocess.run(cmd,cwd=d,check=True)
            if not path.exists(): tmp.replace(path)
    handle=ct.CDLL(str(path))
    i,b=ct.c_int,ct.c_void_p
    f=handle.history
    f.argtypes=[b,i,b,i,b,i,i,b,b]
    f.restype=i
    return f,handle

def history(ev,rows,c,k,h,last):
    check(all(x.dtype==np.int32 and x.flags.c_contiguous for x in (ev,c,h,last)) and
          ev.shape[0]==3 and (np.diff(ev[2])>=0).all() and (ev[:2].min()>0) and h.shape==(len(c),k) and last.shape==c.shape,'bad shape/order')
    if rows is not None:
        rows=np.ascontiguousarray(rows,dtype='i')
        check(len(rows)==len(c) and rows.min()>=0 and rows.max()<ev.shape[1],'rows')
    result=lib()[0](ev.ctypes.data,ev.shape[1],None if rows is None else rows.ctypes.data,len(c),
                 c.ctypes.data,c.shape[1],k,h.ctypes.data,last.ctypes.data)
    check(result==len(c),'prefix failed '+str(result))

def negative_times(events, neg, capacity):
    check(events.flags.c_contiguous and events.dtype==np.int32 and neg.dtype==np.int32
          and neg.flags.c_contiguous and neg.shape==(events.shape[1],), "Input format")
    last=np.empty_like(neg)
    fn=lib()[1].last_negative
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
    fn.restype=ct.c_int
    check(fn(events.ctypes.data,len(neg),neg.ctypes.data,last.ctypes.data,capacity)==len(neg),"Negative timestamps")
    return last
