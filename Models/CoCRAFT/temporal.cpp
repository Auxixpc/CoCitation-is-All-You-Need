// Immutable directed incoming lists for shuffled BPR batches.
// Store only the first timestamp of each directed pair. The prefix before
// a query time then contains exactly the sources in the online memory.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

using Id = std::int32_t;
struct Edge { Id src, ts; };
struct Bucket {
    int offset = 0, count = 0;
    std::size_t table = 0;
    unsigned mask = 0;
};
struct Prefix {
    const Bucket* bucket;
    int size;
    double norm;
};

struct Incoming {
    std::vector<Bucket> nodes;
    std::vector<Edge> edges;
    std::vector<int> slots;

    // Keep the row index, or -1 when the directed pair is absent.
    std::size_t slot(const Bucket& b, Id src) const {
        unsigned p = (unsigned(src) * 2654435761u) & b.mask;
        while (slots[b.table+p] != -1 && edges[slots[b.table+p]].src != src)
            p = (p+1) & b.mask;
        return b.table+p;
    }
    Incoming(const Id* events, int n) : edges(n) {
        const Id *src = events, *dst = events+n, *ts = events+2*n;
        nodes.resize(1+std::size_t(*std::max_element(dst, dst+n)));
        for (int i=0; i<n; ++i) ++nodes[dst[i]].count;
        int offset = 0;
        std::size_t table = 0;
        for (auto& b: nodes) {
            b.offset = offset;
            b.table = table;
            offset += b.count;
            if (b.count) {
                unsigned capacity = 2;
                while (capacity <= unsigned(b.count) + unsigned(b.count)/2) capacity *= 2;
                b.mask = capacity-1;
                table += capacity;
            }
            b.count = 0;
        }
        slots.resize(table, -1);
        for (int i=0; i<n; ++i) {
            auto& b = nodes[dst[i]];
            int& pos = slots[slot(b, src[i])];
            if (pos == -1) {
                pos = b.offset + b.count++;
                edges[pos] = {src[i], ts[i]};
            }
        }
    }
    Prefix before(Id v, Id u, Id t) const {
        if (std::size_t(v) >= nodes.size() || !nodes[v].count) return {nullptr,0,0.};
        const auto& b = nodes[v];
        const auto* begin = edges.data()+b.offset;
        const int size = int(std::lower_bound(begin, begin+b.count, t,
            [](const Edge& a, Id at) {return a.ts < at;}) - begin);
        if (size == 0) return {nullptr,0,0.};
        const int self = slots[slot(b,u)];
        const int degree = size - int(self != -1 && self < b.offset+size);
        return {&b, size, degree ? 1./std::sqrt(1.+degree) : 0.};
    }
    int common(Prefix a, Prefix b, Id u) const {
        if (a.size > b.size) std::swap(a,b);
        const int end = b.bucket->offset + b.size;
        int count = 0;
        for (int i=0; i<a.size; ++i) {
            const Id x = edges[a.bucket->offset+i].src;
            if (x == u) continue;
            const int pos = slots[slot(*b.bucket,x)];
            count += int(pos != -1 && pos < end);
        }
        return count;
    }
};

EXPORT Incoming* build_index(const Id* events, int n) {
    try { return new Incoming(events,n); }
    catch (...) { return nullptr; }
}
EXPORT void free_index(Incoming* index) { delete index; }

// Called concurrently for disjoint blocks. No mutable graph or future edges
// participate in the scores, even if training consumes blocks out of order.
EXPORT void common_terms(const Incoming* index, const Id* src, const Id* times,
                         const Id* histories, const Id* cands, int rows,
                         int width, int cols, float* terms) {
    for (int i=0; i<rows; ++i) {
        const auto* h = histories + std::size_t(i)*width;
        if (!h[0]) continue;
        const Id u = src[i], t = times[i];
        for (int k=0; k<cols; ++k) {
            const auto pos = std::size_t(i)*cols+k;
            const Id v = cands[pos];
            const auto a = index->before(v,u,t);
            if (!a.norm) continue;
            for (int j=0; j<width && h[j]; ++j) {
                if (v == h[j]) continue;
                const auto b = index->before(h[j],u,t);
                if (b.norm) terms[pos*width+j] = float(index->common(a,b,u)*a.norm*b.norm);
            }
        }
    }
}
