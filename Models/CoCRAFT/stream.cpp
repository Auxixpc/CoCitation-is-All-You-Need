// Use the original ring, directed edge deduplication and per-position terms.
// One temporal cursor supplies the CRAFT history, candidate clocks and common sources.
#include "../CoCitationMemory/memory.cpp"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

struct Stream : Memory {
    explicit Stream(int k) : Memory(k) {}
    int cursor = 0;
    int previous_query = -1;
    std::vector<Id> last;
};

API Stream* create_stream(int width) {
    return new (std::nothrow) Stream(width);
}

API void destroy_stream(Stream* graph) {
    delete graph;
}

API int query_stream(Stream* graph, const Id* events, int n, const Id* queries, int rows,
                     const Id* candidates, int cols, int threads, Id* hist, Id* clocks,
                     float* terms) {
    const Id *src = events, *dst = events+n, *ts = events+2*n;
    const int k = graph->width;
    try {
        for (int i=0; i<rows; ++i) {
            if (queries[i] <= (i ? queries[i-1] : graph->previous_query) || queries[i] >= n)
                return -1;
        }
        for (int i=0; i<rows; ) {
            const int at = ts[queries[i]];
            // Even if a time group straddles two calls, no query can see another
            // edge at its own timestamp. This also consumes unscored history rows.
            while (graph->cursor < n && ts[graph->cursor] < at) {
                const int p = graph->cursor++;
                graph->observe(src[p], dst[p]);
                if (graph->last.size() < graph->nodes.size())
                    graph->last.resize(graph->nodes.size(), -100000);
                graph->last[src[p]] = graph->last[dst[p]] = ts[p];
            }
            if (graph->cursor > queries[i] ||
                (graph->cursor && ts[graph->cursor-1] >= at)) return -2;
            int end = i+1;
            while (end<rows && ts[queries[end]] == at) ++end;
            for (int r=i; r<end; ++r) {
                const auto u = src[queries[r]];
                if (size_t(u) < graph->nodes.size()) {
                    const Node& node = graph->nodes[u];
                    for (int j=0; j<int(node.recent.size()); ++j)
                        hist[size_t(r)*k+j] = node.at(j);
                }
                for (int j=0; j<cols; ++j) {
                    const auto slot = size_t(r)*cols+j;
                    const auto v = size_t(candidates[slot]);
                    clocks[slot] = v < graph->last.size() ? graph->last[v] : -100000;
                    if (clocks[slot] >= at) return -3;
                }
            }
            #pragma omp parallel for schedule(static) num_threads(threads) if(end-i >= 12 && threads > 1)
            for (int r=i; r<end; ++r) {
                graph->predict_row(src[queries[r]], candidates+size_t(r)*cols,
                                   cols, terms+size_t(r)*cols*k);
            }
            i = end;
        }
        graph->previous_query = queries[rows-1];
        return rows;
    } catch (const std::bad_alloc&) { return -4; }
}
