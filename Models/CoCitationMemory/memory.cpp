// Online common-source memory. Only observe() can add a directed edge.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <new>
#include <unordered_set>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

using Id = std::int32_t;

static int lowest_bit(std::uint64_t bits) {
#ifdef _MSC_VER
    unsigned long position;
    _BitScanForward64(&position, bits);
    return static_cast<int>(position);
#else
    return __builtin_ctzll(bits);
#endif
}

struct Node {
    std::vector<Id> recent;       // circular buffer of incident neighbors in arrival order
    std::size_t oldest = 0;
    std::vector<Id> incoming;     // distinct sources of directed edges into this node

    void append(Id other, int k) {
        if (recent.size() < static_cast<std::size_t>(k)) recent.push_back(other);
        else {
            recent[oldest] = other;
            oldest = (oldest + 1) % recent.size();
        }
    }
    Id at(int j) const { return recent[(oldest + j) % recent.size()]; }
};

struct Memory {
    explicit Memory(int k) : width(k) {}
    int width;
    std::vector<Node> nodes;
    std::unordered_set<std::uint64_t> directed_pairs;

    void observe(Id u, Id v) {
        auto need = static_cast<std::size_t>(std::max(u, v)) + 1;
        if (need > nodes.size()) nodes.resize(need);
        // Match the native recent sampler, including its two slots for a self-loop.
        nodes[u].append(v, width);
        nodes[v].append(u, width);
        auto pair = (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint32_t>(v);
        if (directed_pairs.insert(pair).second) nodes[v].incoming.push_back(u);
    }

    void predict_row(Id u, const Id* candidates, int nc, float* terms) const {
        if (static_cast<std::size_t>(u) >= nodes.size()) return;
        const auto& query = nodes[u];
        const int nh = static_cast<int>(query.recent.size());
        // A bit denotes a history position. A common source marks all its positions,
        // preserving repeated neighbors while counting each third-party source once.
        static thread_local std::vector<std::uint64_t> slots;
        static thread_local std::vector<Id> touched;
        if (slots.size() < nodes.size()) slots.resize(nodes.size());
        for (int start = 0; start < nh; start += 64) {
            const int length = std::min(64, nh - start);
            std::array<Id, 64> history;
            std::array<double, 64> inv_history;
            for (int j = 0; j < length; ++j) {
                Id h = history[j] = query.at(start + j);
                const auto& incoming = nodes[h].incoming;
                auto degree = incoming.size();
                for (Id x : incoming) {
                    if (x == u) { --degree; continue; }
                    if (!slots[x]) touched.push_back(x);
                    slots[x] |= std::uint64_t{1} << j;
                }
                inv_history[j] = 1.0 / std::sqrt(1.0 + degree);
            }
            if (touched.empty()) continue;
            for (int col = 0; col < nc; ++col) {
                Id v = candidates[col];
                if (!v || static_cast<std::size_t>(v) >= nodes.size()) continue;
                const auto& incoming = nodes[v].incoming;
                auto degree = incoming.size();
                std::uint64_t support = 0;
                std::array<int, 64> counts{};
                for (Id x : incoming) {
                    if (x == u) { --degree; continue; }
                    auto bits = slots[x];
                    support |= bits;
                    while (bits) {
                        ++counts[lowest_bit(bits)];
                        bits &= bits - 1;
                    }
                }
                if (!support) continue;
                const double inv_v = 1.0 / std::sqrt(1.0 + degree);
                while (support) {
                    const int j = lowest_bit(support);
                    if (history[j] != v)
                        terms[static_cast<std::size_t>(col) * width + start + j] = counts[j] * inv_v * inv_history[j];
                    support &= support - 1;
                }
            }
            for (Id x : touched) slots[x] = 0;
            touched.clear();
        }
    }
};

extern "C" {
Memory* new_memory(int width) { return new (std::nothrow) Memory(width); }
void free_memory(Memory* memory) { delete memory; }

int observe(Memory* memory, const Id* src, const Id* dst, std::size_t count) {
    try {
        for (std::size_t i = 0; i < count; ++i) memory->observe(src[i], dst[i]);
        return 0;
    } catch (const std::bad_alloc&) { return -1; }
}

void predict(const Memory* memory, const Id* sources, const Id* candidates,
             int rows, int columns, int threads, float* terms) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(rows >= 12 && threads > 1)
    for (int row = 0; row < rows; ++row)
        memory->predict_row(sources[row], candidates + static_cast<std::size_t>(row) * columns,
                            columns, terms + static_cast<std::size_t>(row) * columns * memory->width);
}
}
