#include "markov/trace_graph/simulation/program_execution.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace markov::trace_graph::simulation {
namespace {

void append_description(CriticalPath & path, const planning::PlannedOperation & operation) {
    PathPosition position{};
    if (const auto & address = operation.position) position = { address->request, address->iteration, address->participant, address->port };

    if (const auto * work = std::get_if<std::reference_wrapper<const planning::Work>>(&operation.cost)) {
        const auto & kind = work->get().kind;
        path.append({ kind.operation, kind.implementation, kind.timing_scope, true }, position);
    }
    else if (const auto * client = std::get_if<planning::SourceClientDelay>(&operation.cost)) {
        position.request = client->request;
        path.append({ "source_client", {}, planning::client_interval_name(client->interval) }, position);
    }
    else if (std::holds_alternative<planning::SourceCpuGap>(operation.cost)) path.append({ "source_cpu", {}, "delay" }, position);
    else if (std::holds_alternative<planning::SourceRegionGap>(operation.cost)) path.append({ "source_region", {}, "delay" }, position);
    else if (operation.reservation) path.append({ "bandwidth_reservation", {}, "service" }, position);
    else path.append({ "boundary", {}, "boundary" }, position);
}

} // namespace

ProgramExecution::ProgramExecution(planning::Program & program, cost::Queries & costs, std::size_t resources, std::span<const cost::ScalingRule> scaling,
                                   bool record_graph, bool bottlenecks)
    : program_(program),
      costs_(costs),
      clock_(resources, *this, record_graph || bottlenecks),
      scaling_(scaling),
      record_graph_(record_graph) {
    if (bottlenecks) critical_.emplace();
}

std::optional<graph::NodeId> ProgramExecution::submit(planning::PlannedMutation mutation) {
    if (!gaps_.empty()) return std::nullopt;

    Mutation bound{ mutation.owner, {}, std::move(mutation.dependencies) };
    std::map<cost::Coverage, std::size_t> coverage;
    std::vector<OperationEvidence> evidence;
    for (const auto & operation : mutation.operations) {
        const cost::Response * response = nullptr;
        if (const auto * work = std::get_if<std::reference_wrapper<const planning::Work>>(&operation.cost)) {
            if (operation.source_cost_exclusion) response = &costs_.query_remainder(work->get(), *operation.source_cost_exclusion);
            else if (operation.source_cost) response = &costs_.query_observation(work->get(), *operation.source_cost);
            else if (operation.source_native_work) response = &costs_.query_source_work(work->get(), *operation.source_native_work, operation.resource);
            else if (operation.source_operation) response = &costs_.query_source(work->get(), *operation.source_operation, operation.resource);
            else response = &costs_.query(work->get());

            // Keep the extent of extrapolation for this target, not a per-node trace.
            if (response->duration_ns && response->coverage == cost::Coverage::Extrapolated) {
                auto & outside = extrapolation_[*response->model];
                for (const auto & name : response->affected_features) {
                    const auto value = work->get().features.at(name);
                    auto & range = outside.try_emplace(name, value, value).first->second;
                    range.lower = std::min(range.lower, value);
                    range.upper = std::max(range.upper, value);
                }
            }
        }
        else if (const auto * delay = std::get_if<planning::SourceRegionGap>(&operation.cost)) response = &costs_.query_region_gap(delay->interval);
        else if (const auto * client = std::get_if<planning::SourceClientDelay>(&operation.cost))
            response = &costs_.query_client_delay(client->request, client->interval);
        else if (const auto * interval = std::get_if<planning::SourceCpuGap>(&operation.cost))
            response = &costs_.query_source_cpu_gap(interval->interval, operation.resource);

        // Copy referenced work only for a missing response or explicit graph
        // diagnostics. Normal prediction keeps the caller's borrowed work.
        const auto describe = [&]() -> CostWork {
            if (const auto * work = std::get_if<std::reference_wrapper<const planning::Work>>(&operation.cost)) return work->get();
            if (const auto * gap = std::get_if<planning::SourceRegionGap>(&operation.cost)) return *gap;
            if (const auto * client = std::get_if<planning::SourceClientDelay>(&operation.cost)) return *client;
            return std::get<planning::SourceCpuGap>(operation.cost);
        };
        if (response && !response->duration_ns) {
            if (seen_gaps_.insert(response).second) gaps_.push_back({ describe(), *response });
            continue;
        }
        if (response) ++coverage[*response->coverage];
        const bool delay = operation.delay || (response && !std::holds_alternative<std::reference_wrapper<const planning::Work>>(operation.cost));
        auto duration = response ? *response->duration_ns : 0;
        auto kind = !response ? graph::NodeKind::Boundary : delay ? graph::NodeKind::Delay : graph::NodeKind::Service;
        if (operation.reservation) {
            const auto & reservation = *operation.reservation;
            const auto ns = std::ceil(static_cast<long double>(reservation.bytes) * 1e9L / reservation.bytes_per_sec);
            if (!std::isfinite(ns) || ns < 0 || ns >= std::numeric_limits<graph::Time>::max())
                throw std::runtime_error("Bandwidth reservation exceeds the execution clock range");
            duration = static_cast<graph::Time>(ns);
            kind = graph::NodeKind::Service;
        }
        bound.operations.push_back({
            { duration, operation.resource, kind },
            operation.completion,
            operation.owner
        });
        if (critical_) append_description(*critical_, operation);
        if (record_graph_)
            evidence.push_back({ response ? std::optional(describe()) : std::nullopt,
                                 response ? response->coverage : std::nullopt,
                                 operation.owner.value_or(mutation.owner),
                                 operation.completion,
                                 operation.position,
                                 operation.source_cost_exclusion });
    }
    if (!gaps_.empty()) {
        clock_.stop();
        return std::nullopt;
    }
    if (scaling_.enabled()) {
        for (std::size_t id = 0; id < mutation.operations.size(); ++id) {
            const auto * work = std::get_if<std::reference_wrapper<const planning::Work>>(&mutation.operations[id].cost);
            if (!work) continue;

            const auto & kind = work->get().kind;
            const auto label = kind.operation + ":" + kind.implementation + ":" + kind.timing_scope;
            auto & duration = bound.operations[id].node.duration_ns;
            duration = scaling_.apply(label, duration);
        }
    }
    const auto begin = clock_.submit(std::move(bound));
    operations_.insert(operations_.end(), std::make_move_iterator(evidence.begin()), std::make_move_iterator(evidence.end()));
    for (const auto & [kind, count] : coverage) coverage_[kind] += count;
    return begin;
}

void ProgramExecution::on_event(Execution &, const Event & event) {
    program_.on_event(*this, event);
    if (!work_finished_ns_ && program_.complete()) work_finished_ns_ = clock_.now_ns();
}

ProgramResult ProgramExecution::run() {
    program_.start(*this);
    if (gaps_.empty()) clock_.run();
    if (gaps_.empty() && !program_.complete()) throw std::runtime_error("No pending event can complete the generated program");

    std::optional<GeneratedGraph> graph;
    double attribution_sec = 0;
    if (records_positions() && gaps_.empty()) {
        const auto begin = std::chrono::steady_clock::now();
        if (record_graph_) graph.emplace();
        clock_.describe_generated(graph ? &*graph : nullptr, critical_ ? &*critical_ : nullptr);
        attribution_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }
    return {
        clock_.take_result(),
        std::move(gaps_),
        std::move(coverage_),
        std::move(extrapolation_),
        { scaling_.matched().begin(), scaling_.matched().end() },
        std::move(graph),
        std::move(operations_),
        work_finished_ns_.value_or(clock_.now_ns()),
        std::move(critical_),
        attribution_sec
    };
}

} // namespace markov::trace_graph::simulation
