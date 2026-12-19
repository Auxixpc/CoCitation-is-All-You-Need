// The two builds share the original store, cutoffs and candidate lists. Each DLL
// contains just one scoring path. No normalized score buffer is allocated for CCC.
#include "../../Models/CoCitationMemory/memory.cpp"
#include <omp.h>
#include <numeric>

#ifdef COUNT_ONLY
using Value = std::int64_t;
#else
using Value = float;
#endif

struct Mark { std::uint64_t bits=0; std::uint32_t tag=0; };
struct ThreadState {
    std::vector<Mark> marks;
    std::uint32_t token=0;
};
struct Entry { Id node; int size; };
struct State : Memory {
    std::vector<ThreadState> work;
    std::vector<Entry> past;
    std::vector<int> sizes, lengths, order, cuts;
    Id last_observed=-1;
    State(int width,int threads):Memory(width),work(threads) {}

    int size_at_query(Id v) const {
        return v>0 && static_cast<std::size_t>(v)<nodes.size() ?
            static_cast<int>(nodes[v].incoming.size()) : 0;
    }
    // At time t copy the K history positions, and the lengths of append-only
    // incoming lists. Later events cannot change these frozen prefixes.
    void freeze(int row,Id u,const Id* candidates,int nc) {
        int len=static_cast<std::size_t>(u)<nodes.size() ?
            static_cast<int>(nodes[u].recent.size()) : 0;
        lengths[row]=len;
        for(int j=0;j<len;++j) {
            Id h=nodes[u].at(j);
            past[row*width+j]={h,size_at_query(h)};
        }
        for(int j=0;j<nc;++j) sizes[row*nc+j]=size_at_query(candidates[j]);
    }

    void score(int begin,int end,const Id* src,const Id* cand,int nc,Value* out,ThreadState& s) const {
        int row=order[begin],len=lengths[row];
        if(!len) return;
        Id u=src[row];
        if(s.marks.size()<nodes.size()) s.marks.resize(nodes.size());
        for(int block=0;block<len;block+=64) {
            int k=std::min(64,len-block);
            const Entry* hist=past.data()+row*width+block;
            const auto tag=++s.token;
#ifndef COUNT_ONLY
            double inv[64];
#endif
            bool any=false;
            for(int j=0;j<k;++j) {
                const Id* incoming=nodes[hist[j].node].incoming.data();
                const int n=hist[j].size;
                int degree=n;
                for(int a=0;a<n;++a) {
                    Id x=incoming[a];
                    if(x==u) { --degree; continue; }
                    Mark& m=s.marks[x];
                    if(m.tag!=tag) { m.tag=tag; m.bits=0; }
                    m.bits |= std::uint64_t{1}<<j;
                    any=true;
                }
#ifndef COUNT_ONLY
                inv[j]=1.0/std::sqrt(1.0+degree);
#endif
            }
            if(!any) continue;
            for(int b=begin;b<end;++b) {
                const int start=order[b]*nc;
                for(int col=start;col<start+nc;++col) {
                    int n=sizes[col];
                    if(!n) continue;
                    Id v=cand[col];
                    const Id* list=nodes[v].incoming.data();
#ifdef COUNT_ONLY
                    // A source may cover multiple history positions. Eliminate
                    // positions where the historical neighbor equals v.
                    std::uint64_t mask=~std::uint64_t{0};
                    for(int j=0;j<k;++j)
                        if(hist[j].node==v) mask &= ~(std::uint64_t{1}<<j);
                    std::int64_t total=0;
                    for(int a=0;a<n;++a) {
                        const Mark& m=s.marks[list[a]];
                        if(m.tag==tag) total+=__popcnt64(m.bits & mask);
                    }
                    out[col]+=total;
#else
                    int degree=n;
                    std::uint64_t used=0;
                    int counts[64]={};
                    for(int a=0;a<n;++a) {
                        Id x=list[a];
                        if(x==u) { --degree; continue; }
                        const Mark& m=s.marks[x];
                        if(m.tag!=tag) continue;
                        auto bits=m.bits;
                        used |= bits;
                        while(bits) {
                            ++counts[lowest_bit(bits)];
                            bits &= bits-1;
                        }
                    }
                    if(!used) continue;
                    double iv=1.0/std::sqrt(1.0+degree);
                    while(used) {
                        int j=lowest_bit(used);
                        if(hist[j].node!=v) out[col*width+block+j]=counts[j]*iv*inv[j];
                        used &= used-1;
                    }
#endif
                }
            }
        }
    }

    void score_batch(int n,const Id* src,const Id* ts,const Id* cand,int nc,Value* out) {
        order.resize(n);
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b) {
            return ts[a]==ts[b]? src[a]<src[b] : ts[a]<ts[b];
        });
        cuts.clear();
        int left=0;
        cuts.push_back(0);
        for(int i=1;i<n;++i) {
            int a=order[left],b=order[i];
            if(i-left>=32 || src[a]!=src[b] || ts[a]!=ts[b]) {
                left=i; cuts.push_back(i);
            }
        }
        cuts.push_back(n);
        int jobs=static_cast<int>(cuts.size())-1, threads=static_cast<int>(work.size());
        #pragma omp parallel for schedule(dynamic,2) num_threads(threads)
        for(int i=0;i<jobs;++i)
            score(cuts[i],cuts[i+1],src,cand,nc,out,work[omp_get_thread_num()]);
    }
};

extern "C" {
State* make_state(int k,int threads) { return new State(k,threads); }
void release_state(State* state) { delete state; }
int fit_state(State* s,const Id* u,const Id* v,const Id* t,int n) {
    try {
        for(int i=0;i<n;++i) {
            if(t[i]<s->last_observed) return -2;
            s->observe(u[i],v[i]); s->last_observed=t[i];
        }
        return 0;
    } catch(const std::bad_alloc&) {return -1;}
}

int replay_state(State* s,const Id* u,const Id* v,const Id* t,int n,
                 const Id* src,const Id* time,const Id* cand,int q,int cols,Value* out) {
    try {
        int cursor=0;
        s->past.resize(q*s->width); s->sizes.resize(q*cols); s->lengths.resize(q);
        for(int i=0;i<q;++i) {
            if(i && time[i]<time[i-1]) return -2;
            while(cursor<n && t[cursor]<time[i]) {
                if(t[cursor]<s->last_observed) return -2;
                s->observe(u[cursor],v[cursor]);
                s->last_observed=t[cursor++];
            }
            if(s->last_observed>=time[i]) return -3;
            s->freeze(i,src[i],cand+i*cols,cols);
        }
        s->score_batch(q,src,time,cand,cols,out);
        return cursor;
    } catch(const std::bad_alloc&) {return -1;}
}
}
