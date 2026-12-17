#include "markov/trace_graph/simulation/critical_path.hpp"

#include <algorithm>
#include <cstddef>
#include <tuple>

namespace markov::trace_graph::simulation {

graph::Time PathSummary::overlap(const PathStep & step) const {
    return std::max<graph::Time>(0, std::min(end_ns, step.end_ns) - std::max(begin_ns, step.start_ns));
}

void CriticalPath::append(StageName name, PathPosition position) {
    const auto key = std::tie(name.operation, name.implementation, name.timing_scope, name.scalable);
    auto found = labels_.find(key);
    if (found == labels_.end()) found = labels_.emplace(Name(key), labels_.size()).first;

    steps_.push_back({ found->second, position });
}

void CriticalPath::observe(graph::NodeId id, std::size_t resource, graph::Time start_ns, graph::Time end_ns) {
    auto & step = steps_[id];

    // Exported graphs omit cancellations. Use their compact node numbering
    // even in summary-only mode, where the graph itself never exists.
    step.node = completed_++;
    step.resource = resource;
    step.start_ns = start_ns;
    step.end_ns = end_ns;
}

void CriticalPath::connect(graph::Edge edge, bool details) {
    auto & step = steps_[edge.to];
    if (steps_[edge.from].end_ns != step.start_ns) return;

    // The same upstream operation can be a submission, a data producer and
    // a lane predecessor. Only distinct upstream IDs represent a tie.
    if (step.predecessor == edge.from) {
        step.dependencies |= dependency_bit(edge.kind);
        return;
    }

    // Select the lowest ID regardless of edge visitation order. Preserve
    // the displaced predecessor and all its labels when the selection changes.
    if (!step.predecessor || edge.from < *step.predecessor) {
        if (details && step.predecessor) alternatives_[edge.to][*step.predecessor] = step.dependencies;
        step.alternative = step.predecessor;
        step.predecessor = edge.from;
        step.dependencies = dependency_bit(edge.kind);
    }
    else {
        if (details) alternatives_[edge.to][edge.from] |= dependency_bit(edge.kind);
        if (!step.alternative || edge.from < *step.alternative) step.alternative = edge.from;
    }
}

PathSummary CriticalPath::summarize(graph::Time begin_ns, graph::NodeId response, bool details) const {
    PathSummary result{ begin_ns, steps_[response].end_ns };
    result.stages.resize(labels_.size());
    for (const auto & [key, index] : labels_) {
        const auto & [operation, implementation, timing, scalable] = key;
        result.stages[index].name = { operation, implementation, timing, scalable };
    }

    // Interval totals include overlapping lanes. They are distinct from
    // elapsed time and must never be used as the HTTP denominator.
    for (const auto & step : steps_) {
        result.tail_ns = std::max(result.tail_ns, step.end_ns - result.end_ns);
        const auto duration = result.overlap(step);
        if (!duration) continue;

        auto & stage = result.stages[step.stage];
        ++stage.count;
        stage.interval_sum_ns += duration;
    }

    // Walk through zero-time joins as well. A missing tight predecessor ends
    // the explanation and leaves the remaining HTTP interval unattributed.
    auto id = response;
    while (steps_[id].end_ns > begin_ns) {
        const auto & step = steps_[id];
        if (details) result.path.push_back(id);

        const auto duration = result.overlap(step);
        if (duration) {
            auto & stage = result.stages[step.stage];
            ++stage.critical_count;
            stage.critical_ns += duration;
            stage.dependencies |= step.dependencies;
            result.attributed_ns += duration;
            if (!result.longest || duration > result.overlap(steps_[*result.longest])) result.longest = id;
        }

        if (step.alternative) ++result.tied_joins;
        if (step.start_ns <= begin_ns || !step.predecessor) break;
        id = *step.predecessor;
    }
    std::ranges::reverse(result.path);
    return result;
}

} // namespace markov::trace_graph::simulation
