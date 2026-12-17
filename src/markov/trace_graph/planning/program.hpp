#pragma once

#include "markov/trace_graph/graph/graph.hpp"
#include "markov/trace_graph/planning/work.hpp"
#include "markov/trace_graph/simulation/events.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace markov::trace_graph::planning {

struct Boundary {};

struct SourceRegionGap {
    std::size_t interval;
};

// Client intervals reference the source request without a detailed graph.
// BetweenRequests ends at this request's start, outside its HTTP duration.
struct SourceClientDelay {
    std::size_t request;
    ClientInterval interval;
};

// A source inter-call interval is a residual approximation, not proven service.
// shortcut: preserve the same caller recipe; replace when host work changes.
struct SourceCpuGap {
    std::size_t interval;
};

// Diagnostic address in the generated execution, separate from cost features.
// Port names are static literals; an unknown participant stays unqualified.
struct OperationPosition {
    std::optional<std::size_t> request;
    std::size_t iteration;
    std::optional<std::size_t> participant;
    std::string_view port;

    // Full logical token ancestry through the last page of this operation.
    std::optional<std::vector<std::int64_t>> data = std::nullopt;
};

// A declared service quota reserves future admission, independently of native work cost.
struct BandwidthReservation {
    std::size_t bytes;
    double bytes_per_sec;
};

struct PlannedOperation {
    std::size_t resource;

    // Work references live through the synchronous submit call. A boundary is
    // explicitly cost-free; missing work is never represented by a null pointer.
    std::variant<Boundary, std::reference_wrapper<const Work>, SourceRegionGap, SourceClientDelay, SourceCpuGap> cost;
    std::optional<simulation::Action> completion = std::nullopt;
    bool delay = false; // Readiness latency; it does not occupy a service resource.
    std::optional<std::size_t> source_operation = std::nullopt;
    std::optional<std::size_t> source_native_work = std::nullopt;
    std::optional<simulation::Component> owner = std::nullopt;
    std::optional<OperationPosition> position = std::nullopt;
    std::optional<BandwidthReservation> reservation = std::nullopt;
    // A closed observed response is reusable only with the same work variables.
    std::optional<std::size_t> source_cost = std::nullopt;
    // A modeled envelope can be partitioned around an unchanged observed part.
    std::optional<std::size_t> source_cost_exclusion = std::nullopt;
};

struct PlannedMutation {
    simulation::Component owner;
    std::vector<PlannedOperation> operations;
    std::vector<graph::Edge> dependencies;
};

class ProgramRuntime {
public:
    virtual ~ProgramRuntime() = default;
    virtual graph::NodeId next_node() const = 0;

    // Request/rank addresses are cheap. Full token ancestry belongs only
    // to detailed graph export for matching against independent observations.
    virtual bool records_positions() const = 0;
    virtual bool records_graph() const = 0;
    virtual graph::Time now_ns() const = 0;
    virtual std::optional<graph::NodeId> submit(PlannedMutation mutation) = 0;
    virtual std::size_t schedule_at(graph::Time time_ns, simulation::Component owner, simulation::Action action) = 0;
    virtual void cancel_timer(std::size_t timer) = 0;
};

class Program {
public:
    virtual ~Program() = default;
    virtual void start(ProgramRuntime & runtime) = 0;
    virtual void on_event(ProgramRuntime & runtime, const simulation::Event & event) = 0;
    virtual bool complete() const = 0;
};

} // namespace markov::trace_graph::planning
