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

struct Batch {
    std::string request;
    std::size_t iteration;
    std::size_t query_tokens, context_tokens;
    trace_graph::source::Time begin_ns, end_ns;
    std::vector<LayerRouting> layers;
    std::size_t source_cost;
    std::size_t frontend_cost = 0;

    trace_graph::planning::Work forward_work(std::size_t resident, std::size_t threads, std::size_t pools, std::size_t expert_blocks) const;
};

struct KtSource {
    PreparedSource source;
    std::vector<Batch> batches;
    std::vector<std::size_t> request_tails;
};

KtSource read_source(trace_graph::source::ProfileManifest manifest, const nlohmann::json & captured, std::size_t expert_blocks);

} // namespace markov::adapters::ktransformers
