#pragma once

#include "markov/trace_graph/graph/graph.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace markov::trace_graph::simulation {

using DependencyMask = std::uint32_t;

constexpr DependencyMask dependency_bit(graph::EdgeKind kind) { return DependencyMask{ 1 } << static_cast<unsigned>(kind); }

// A measured response can cover several devices. Keep its timing scope when
// attributing a delay, even if its service runs in a single simulated lane.
struct StageName {
    std::string_view operation;
    std::string_view implementation;
    std::string_view timing_scope;
    bool scalable = false;
};

struct StageTime {
    StageName name;
    std::size_t count = 0;
    std::size_t critical_count = 0;
    std::uint64_t interval_sum_ns = 0;
    graph::Time critical_ns = 0;
    DependencyMask dependencies = 0;
};

struct PathPosition {
    std::optional<std::size_t> request;
    std::optional<std::size_t> iteration;
    std::optional<std::size_t> participant;

    // Borrowed from a planning literal or the input observations/recording.
    std::string_view port{};
};

struct PathStep {
    std::size_t stage;
    PathPosition position;
    graph::NodeId node = 0;
    std::size_t resource = 0;
    graph::Time start_ns = 0, end_ns = 0;
    std::optional<graph::NodeId> predecessor = std::nullopt;
    std::optional<graph::NodeId> alternative = std::nullopt;
    DependencyMask dependencies = 0;
};

struct PathSummary {
    graph::Time begin_ns, end_ns;
    graph::Time attributed_ns = 0, tail_ns = 0;
    std::size_t tied_joins = 0;
    std::optional<graph::NodeId> longest = std::nullopt;
    std::vector<StageTime> stages{};
    std::vector<graph::NodeId> path{};

    graph::Time overlap(const PathStep & step) const;
};

// Live execution and fixed-path replay both feed completed timestamps to this
// observer. No graph reconstruction or second scheduling pass is needed.
class CriticalPath {
public:
    void append(StageName name, PathPosition position = {});
    void observe(graph::NodeId id, std::size_t resource, graph::Time start_ns, graph::Time end_ns);
    void connect(graph::Edge edge, bool details = false);

    // Summary labels borrow this observer's interned strings.
    PathSummary summarize(graph::Time begin_ns, graph::NodeId response, bool details) const;
    std::span<const PathStep> steps() const { return steps_; }
    const auto & alternatives(graph::NodeId id) const { return alternatives_.at(id); }

private:
    using Name = std::tuple<std::string, std::string, std::string, bool>;
    std::map<Name, std::size_t, std::less<>> labels_;
    std::vector<PathStep> steps_;
    std::size_t completed_ = 0;

    // Only detailed export keeps more than one alternate at a join.
    std::map<graph::NodeId, std::map<graph::NodeId, DependencyMask>> alternatives_;
};

} // namespace markov::trace_graph::simulation
