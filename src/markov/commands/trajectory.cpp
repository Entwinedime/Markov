#include "markov/commands/trajectory.hpp"
#include "markov/commands/costs.hpp"
#include "markov/trace_graph/simulation/critical_path.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace markov::commands {
namespace {

using namespace trace_graph;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

const std::map<graph::NodeKind, std::string> node_kinds{
    {  graph::NodeKind::Service,  "service" },
    { graph::NodeKind::Boundary, "boundary" },
    {    graph::NodeKind::Delay,    "delay" }
};
const std::map<graph::EdgeKind, std::string> edge_kinds{
    {   graph::EdgeKind::ResourceOrder,  "resource_order" },
    {    graph::EdgeKind::ObservedFlow,   "observed_flow" },
    {     graph::EdgeKind::ClientOrder,    "client_order" },
    {      graph::EdgeKind::Submission,      "submission" },
    { graph::EdgeKind::Synchronization, "synchronization" },
    {  graph::EdgeKind::DataDependency, "data_dependency" }
};

std::int64_t nonnegative(const Json & raw) {
    if (!raw.is_number_integer() || raw.get<std::int64_t>() < 0) throw std::runtime_error("Execution graph needs nonnegative integer indices and nanoseconds");
    return raw.get<std::int64_t>();
}

std::string work_name(const Json & node) {
    const auto & work = node.at("work");
    if (work.is_null()) return "";
    return work.at("operation").get<std::string>() + ":" + work.at("implementation").get<std::string>() + ":" + work.at("timing_scope").get<std::string>();
}

Json dependencies(simulation::DependencyMask mask) {
    auto names = Json::array();
    for (const auto & [kind, name] : edge_kinds)
        if (mask & simulation::dependency_bit(kind)) names.push_back(name);
    return names;
}

Json stage_report(const simulation::StageTime & stage) {
    return {
        {       "operation",                      stage.name.operation },
        {  "implementation",                 stage.name.implementation },
        {    "timing_scope",                   stage.name.timing_scope },
        {           "count",                               stage.count },
        {  "critical_count",                      stage.critical_count },
        {     "critical_ns",                         stage.critical_ns },
        { "interval_sum_ns",                     stage.interval_sum_ns },
        {     "off_path_ns", stage.interval_sum_ns - stage.critical_ns },
        {    "dependencies",          dependencies(stage.dependencies) }
    };
}

Json longest_report(const simulation::PathSummary & summary, std::span<const simulation::PathStep> steps, const Json & requests) {
    if (!summary.longest) return nullptr;

    const auto describe = [&](std::optional<graph::NodeId> id) -> Json {
        if (!id) return nullptr;

        const auto & step = steps[*id];
        const auto & name = summary.stages[step.stage].name;
        const auto & [request, iteration, participant, port] = step.position;
        return {
            {           "node",                                                                                step.node },
            {      "operation",                                                                           name.operation },
            { "implementation",                                                                      name.implementation },
            {   "timing_scope",                                                                        name.timing_scope },
            {       "resource",                                                                            step.resource },
            {        "request",                                                 request ? Json(*request) : Json(nullptr) },
            {     "request_id", request && *request < requests.size() ? requests[*request].at("request") : Json(nullptr) },
            {      "iteration",                                             iteration ? Json(*iteration) : Json(nullptr) },
            {    "participant",                                         participant ? Json(*participant) : Json(nullptr) },
            {           "port",                                                port.empty() ? Json(nullptr) : Json(port) }
        };
    };
    const auto & step = steps[*summary.longest];
    auto report = describe(summary.longest);
    report["duration_ns"] = summary.overlap(step);
    report["start_ns"] = std::max(step.start_ns, summary.begin_ns);
    report["end_ns"] = std::min(step.end_ns, summary.end_ns);
    report["dependencies"] = dependencies(step.dependencies);
    report["predecessor"] = describe(step.predecessor);
    report["alternative"] = describe(step.alternative);
    return report;
}

void attach_bottlenecks(Json & report, const simulation::CriticalPath & path, graph::Time begin_ns, graph::NodeId response) {
    const bool details = report.contains("execution_graph");
    const auto summary = path.summarize(begin_ns, response, details);
    const auto formal_ns = summary.end_ns - begin_ns;
    const auto steps = path.steps();

    std::vector<const simulation::StageTime *> ranked;
    for (const auto & stage : summary.stages)
        if (stage.count) ranked.push_back(&stage);
    std::ranges::sort(ranked, [](const auto * a, const auto * b) {
        const auto first = std::tie(a->critical_ns, a->interval_sum_ns), second = std::tie(b->critical_ns, b->interval_sum_ns);
        if (first != second) return first > second;
        return std::tie(a->name.operation, a->name.implementation, a->name.timing_scope)
               < std::tie(b->name.operation, b->name.implementation, b->name.timing_scope);
    });

    Json suggestion = nullptr;
    auto stages = Json::array();
    simulation::StageTime rest{
        { "other", {}, {} }
    };
    for (const auto * stage : ranked) {
        const auto & name = stage->name;
        if (suggestion.is_null() && stage->critical_ns && name.scalable) {
            const auto label = std::string(name.operation) + ":" + std::string(name.implementation) + ":" + std::string(name.timing_scope);
            suggestion = {
                {   "name", label },
                { "factor",   0.9 }
            };
        }
        if (stages.size() < 6) stages.push_back(stage_report(*stage));
        else {
            rest.count += stage->count;
            rest.critical_count += stage->critical_count;
            rest.critical_ns += stage->critical_ns;
            rest.interval_sum_ns += stage->interval_sum_ns;
            rest.dependencies |= stage->dependencies;
        }
    }
    if (rest.count) stages.push_back(stage_report(rest));

    report["bottlenecks"] = {
        { "status", summary.attributed_ns == formal_ns ? "complete" : "partial" },
        { "formal_ns", formal_ns },
        { "attributed_ns", summary.attributed_ns },
        { "unexplained_ns", formal_ns - summary.attributed_ns },
        { "tail_ns", summary.tail_ns },
        { "tied_joins", summary.tied_joins },
        { "stages", std::move(stages) },
        { "longest", longest_report(summary, steps, report.at("requests")) },
        { "suggested_scale", std::move(suggestion) },
        { "qualification", "One path through tied predecessors. Intervals can overlap. Configuration changes require a new prediction." }
    };
    if (!details) return;

    auto all = Json::array(), chain = Json::array();
    for (const auto * stage : ranked) all.push_back(stage_report(*stage));
    for (const auto id : summary.path) {
        const auto & step = steps[id];
        auto alternatives = Json::array();
        if (step.alternative) {
            for (const auto & [source, mask] : path.alternatives(id))
                alternatives.push_back({
                    {         "node", steps[source].node },
                    { "dependencies", dependencies(mask) }
                });
        }
        chain.push_back({
            { "node", step.node },
            { "start_ns", std::max(step.start_ns, summary.begin_ns) },
            { "end_ns", std::min(step.end_ns, summary.end_ns) },
            { "duration_ns", summary.overlap(step) },
            { "predecessor", step.predecessor ? Json(steps[*step.predecessor].node) : Json(nullptr) },
            { "alternatives", std::move(alternatives) },
            { "dependencies", dependencies(step.dependencies) }
        });
    }
    report["execution_graph"]["critical_path"] = {
        { "stages",   std::move(all) },
        {  "steps", std::move(chain) }
    };
}

Json generated_graph_report(const simulation::ProgramResult & result) {
    const auto & snapshot = *result.graph;
    const auto & graph = snapshot.graph;
    auto nodes = Json::array();
    for (const auto & node : graph.nodes())
        nodes.push_back({
            { "duration_ns",         node.duration_ns },
            {    "resource",            node.resource },
            {        "kind", node_kinds.at(node.kind) },
            {        "work",                  nullptr }
        });
    for (std::size_t id = 0; id < snapshot.operation_nodes.size(); ++id) {
        if (!snapshot.operation_nodes[id]) continue;

        auto & node = nodes[*snapshot.operation_nodes[id]];
        const auto & evidence = result.operations[id];
        node["execution_node"] = id;
        node["owner"] = evidence.owner;
        node["start_ns"] = result.execution.starts_ns[id];
        node["completion_ns"] = result.execution.completions_ns[id];
        node["coverage"] = evidence.coverage ? Json(cost_coverage_name(*evidence.coverage)) : Json(nullptr);
        node["action"] = evidence.completion ? Json{ { "kind", evidence.completion->kind }, { "subject", evidence.completion->subject } } : Json(nullptr);
        if (evidence.position) {
            const auto & position = *evidence.position;
            node["position"] = {
                {     "request",         position.request ? Json(*position.request) : Json(nullptr) },
                {   "iteration",                                                 position.iteration },
                { "participant", position.participant ? Json(*position.participant) : Json(nullptr) },
                {        "port",                                         std::string(position.port) }
            };
            if (position.data) node["position"]["data"] = *position.data;
        }
        if (!evidence.work)
            node["origin"] = {
                { "type", node.at("kind") == "service" ? "bandwidth_reservation" : "boundary" }
            };
        else if (const auto * work = std::get_if<planning::Work>(&*evidence.work)) {
            node["origin"] = {
                { "type", "work" }
            };
            node["work"] = work_json(*work);
            if (evidence.source_cost_exclusion)
                node["origin"] = {
                    {          "type",                "work_remainder" },
                    { "observed_part", *evidence.source_cost_exclusion }
                };
        }
        else if (const auto * gap = std::get_if<planning::SourceRegionGap>(&*evidence.work))
            node["origin"] = {
                {     "type", "source_region" },
                { "interval",   gap->interval }
            };
        else if (const auto * gap = std::get_if<planning::SourceCpuGap>(&*evidence.work))
            node["origin"] = {
                {     "type",  "source_cpu" },
                { "interval", gap->interval }
            };
        else {
            const auto client = std::get<planning::SourceClientDelay>(*evidence.work);
            node["origin"] = {
                {     "type",                                 "source_client" },
                {  "request",                                  client.request },
                { "interval", planning::client_interval_name(client.interval) }
            };
        }
    }
    for (std::size_t id = 0; id < snapshot.timer_nodes.size(); ++id) {
        if (snapshot.timer_nodes[id])
            nodes[*snapshot.timer_nodes[id]]["origin"] = {
                {  "type", "relative_deadline" },
                { "timer",                  id }
            };
    }
    auto edges = Json::array();
    for (const auto & edge : graph.edges()) edges.push_back({ edge.from, edge.to, edge_kinds.at(edge.kind) });
    return {
        { "nodes", std::move(nodes) },
        { "edges", std::move(edges) },
        { "cancelled_operations", std::ranges::count(result.execution.states, simulation::OperationState::Cancelled) },
        { "qualification",
         "Fixed executed path; callback releases, relative deadlines and observed resource order retained. Timing branches are not regenerated." }
    };
}

void append_recorded_step(simulation::CriticalPath & path, const Json & node) {
    simulation::PathPosition position{};
    if (node.contains("position")) {
        const auto & address = node.at("position");
        if (!address.at("request").is_null()) position.request = nonnegative(address.at("request"));
        position.iteration = nonnegative(address.at("iteration"));
        if (!address.at("participant").is_null()) position.participant = nonnegative(address.at("participant"));
        position.port = address.at("port").get_ref<const std::string &>();
    }

    const auto & work = node.at("work");
    if (!work.is_null()) {
        path.append({ work.at("operation").get_ref<const std::string &>(),
                      work.at("implementation").get_ref<const std::string &>(),
                      work.at("timing_scope").get_ref<const std::string &>(),
                      true },
                    position);
        return;
    }
    const auto & origin = node.at("origin");
    const auto & type = origin.at("type").get_ref<const std::string &>();
    if (type == "source_client") position.request = nonnegative(origin.at("request"));
    const auto & scope = type == "source_client" ? origin.at("interval") : node.at("kind");
    path.append({ type, {}, scope.get_ref<const std::string &>() }, position);
}

} // namespace

void attach_trajectory(nlohmann::json & cell, const simulation::ProgramResult & result, graph::NodeId response) {
    if (result.graph) cell["execution_graph"] = generated_graph_report(result);
    if (!result.critical) return;

    // Both framework adapters require all formal requests to follow warmup.
    const auto begin = Clock::now();
    const auto & requests = cell.at("requests");
    const auto first = std::ranges::find_if(requests, [](const Json & request) { return request.at("formal").get<bool>(); });
    if (first == requests.end()) return;
    attach_bottlenecks(cell, *result.critical, first->at("start_ns").get<graph::Time>(), response);
    cell["bottleneck_analysis_sec"] = result.attribution_sec + std::chrono::duration<double>(Clock::now() - begin).count();
}

nlohmann::json trajectory_replay_report(const adapters::PreparedReplay & input) {
    const auto & selected = std::get<adapters::PredictedTrajectory>(input.input);
    const auto & serialized = selected.cell.at("execution_graph");
    const auto & nodes = serialized.at("nodes");
    if (!input.overrides.empty() && input.overrides.rbegin()->first >= nodes.size())
        throw std::runtime_error("Replay override node is outside the recorded graph");
    cost::NodeScale scaling(input.node_scale);
    graph::Graph graph;
    auto inspected = Json::array();
    std::map<std::string, std::size_t> names;
    for (std::size_t id = 0; id < nodes.size(); ++id) {
        const auto & raw = nodes[id];
        const auto name_of_kind = raw.at("kind").get<std::string>();
        const auto kind = std::ranges::find_if(node_kinds, [&](const auto & item) { return item.second == name_of_kind; });
        if (kind == node_kinds.end()) throw std::runtime_error("Unsupported recorded node kind");
        auto duration = nonnegative(raw.at("duration_ns"));
        if (const auto replacement = input.overrides.find(id); replacement != input.overrides.end()) {
            if (raw.at("origin").at("type") == "relative_deadline") throw std::runtime_error("A configured deadline is not a replaceable operation cost");
            duration = replacement->second;
        }
        if (kind->first == graph::NodeKind::Boundary && duration != 0) throw std::runtime_error("A boundary cannot contain replacement service time");
        const auto name = work_name(raw);
        if (!name.empty()) duration = scaling.apply(name, duration);
        graph.append({ duration, static_cast<std::size_t>(nonnegative(raw.at("resource"))), kind->first });
        if (input.inspect_name && input.inspect_name->empty() && !name.empty()) ++names[name];
        else if (input.inspect_name && !input.inspect_name->empty() && name.contains(*input.inspect_name))
            inspected.push_back({
                {                 "node",                    id },
                {                 "name",                  name },
                { "original_duration_ns", raw.at("duration_ns") },
                {    "bound_duration_ns",              duration }
            });
    }
    for (const auto & raw : serialized.at("edges")) {
        const auto name_of_kind = raw.at(2).get<std::string>();
        const auto kind = std::ranges::find_if(edge_kinds, [&](const auto & item) { return item.second == name_of_kind; });
        if (kind == edge_kinds.end()) throw std::runtime_error("Unsupported recorded dependency kind");
        graph.connect(nonnegative(raw.at(0)), nonnegative(raw.at(1)), kind->first);
    }
    graph.finalize();
    const std::vector<graph::Time> roots(graph.nodes().size(), 0);
    simulation::Execution execution(graph, roots);
    execution.run();
    const auto & result = execution.result();
    for (auto & item : inspected) {
        const auto id = item.at("node").get<graph::NodeId>();
        item["original_start_ns"] = nodes[id].at("start_ns");
        item["original_completion_ns"] = nodes[id].at("completion_ns");
        item["replay_start_ns"] = result.starts_ns[id];
        item["replay_completion_ns"] = result.completions_ns[id];
    }
    std::size_t changed = 0;
    for (std::size_t id = 0; id < nodes.size(); ++id) {
        if (nodes[id].at("origin").at("type") == "relative_deadline") continue;

        changed += result.starts_ns[id] != nodes[id].at("start_ns").get<graph::Time>()
                   || result.completions_ns[id] != nodes[id].at("completion_ns").get<graph::Time>();
    }
    auto requests = Json::array();
    std::optional<graph::Time> formal_begin, formal_end;
    std::optional<graph::NodeId> response;
    for (const auto & request : selected.cell.at("requests")) {
        const auto start = static_cast<std::size_t>(nonnegative(request.at("start_node")));
        const auto end = static_cast<std::size_t>(nonnegative(request.at("response_node")));
        if (start >= roots.size() || end >= roots.size()) throw std::runtime_error("A recorded HTTP endpoint is outside the graph");
        const auto begin_ns = result.starts_ns[start], end_ns = result.completions_ns[end];
        if (request.at("formal").get<bool>()) {
            if (!formal_begin) formal_begin = begin_ns;
            formal_end = end_ns;
            response = end;
        }
        requests.push_back({
            {     "request",                                                                    request.at("request") },
            {      "formal",                                                                     request.at("formal") },
            {    "start_ns",                                                                                 begin_ns },
            { "response_ns",                                                                                   end_ns },
            {   "replay_ns",                                                                        end_ns - begin_ns },
            { "original_ns", request.at("response_ns").get<graph::Time>() - request.at("start_ns").get<graph::Time>() }
        });
    }
    auto rules = Json::array();
    for (std::size_t id = 0; id < input.node_scale.size(); ++id)
        rules.push_back({
            {          "name",   input.node_scale[id].name },
            {        "factor", input.node_scale[id].factor },
            { "matched_nodes",       scaling.matched()[id] }
        });
    Json report{
        {                       "status",                                                                                                                "completed" },
        {                   "prediction",                                                                                               selected.prediction.string() },
        {                       "target",                                                                                                   selected.cell.at("name") },
        {                        "nodes",                                                                                                       graph.nodes().size() },
        {                        "edges",                                                                                                       graph.edges().size() },
        {               "executed_nodes",                                                                                                            result.executed },
        {             "overridden_nodes",                                                                                                     input.overrides.size() },
        { "operation_timing_differences",                                                                                                                    changed },
        {                   "node_scale",                                                                                                           std::move(rules) },
        {              "inspected_nodes",                                                                                                       std::move(inspected) },
        {                "service_names",                                                                                                           std::move(names) },
        {                     "requests",                                                                                                        std::move(requests) },
        {            "formal_replay_sec",                                     formal_begin && formal_end ? Json((*formal_end - *formal_begin) / 1e9) : Json(nullptr) },
        {                "qualification", "Recorded target path with explicit costs; no target-trace matching, branch regeneration or normal accuracy qualification" }
    };
    if (response) {
        const auto begin = Clock::now();
        simulation::CriticalPath path;
        for (graph::NodeId id = 0; id < nodes.size(); ++id) {
            append_recorded_step(path, nodes[id]);
            path.observe(id, graph.nodes()[id].resource, result.starts_ns[id], result.completions_ns[id]);
        }
        for (const auto & edge : graph.edges()) path.connect(edge);
        attach_bottlenecks(report, path, *formal_begin, *response);
        report["bottleneck_analysis_sec"] = std::chrono::duration<double>(Clock::now() - begin).count();
    }
    return report;
}

} // namespace markov::commands
