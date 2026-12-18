#pragma once

#include "markov/adapters/source.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace markov::adapters::ktransformers {

struct LayerRouting {
    std::size_t layer;
    std::vector<std::size_t> expert_counts;
};

// Routing work, not hardware timings. One pair means a token sent to one expert in one layer.
struct ForwardTotals {
    std::size_t calls = 0, cpu_pairs = 0, npu_pairs = 0;
    std::size_t max_context = 0, max_tokens_per_cpu_expert = 0;
    double cpu_expert_load_excess = 0;
};

struct Batch {
    std::string request;
    std::size_t iteration;
    std::size_t query_tokens, context_tokens;
    trace_graph::source::Time begin_ns, end_ns;
    std::vector<LayerRouting> layers;
    std::size_t source_cost;
    std::size_t frontend_cost = 0;

    trace_graph::planning::Work forward_work(std::size_t resident, std::size_t threads, std::size_t pools, std::size_t expert_blocks,
                                             ForwardTotals * totals = nullptr) const;
};

struct KtSource {
    PreparedSource source;
    std::vector<Batch> batches;
    std::vector<std::size_t> request_tails;
};

KtSource read_source(trace_graph::source::ProfileManifest manifest, const nlohmann::json & captured, std::size_t expert_blocks);

} // namespace markov::adapters::ktransformers
