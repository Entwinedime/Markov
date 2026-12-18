#include "markov/commands/prediction.hpp"

#include "markov/commands/costs.hpp"
#include "markov/commands/trajectory.hpp"
#include "markov/trace_graph/simulation/program_execution.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <sys/resource.h>
#include <utility>
#include <variant>
#include <vector>

namespace markov::commands {
namespace {

nlohmann::json routing(const adapters::ktransformers::ForwardTotals & totals) {
    return {
        {                     "calls",                     totals.calls },
        {    "cpu_token_expert_pairs",                 totals.cpu_pairs },
        {    "npu_token_expert_pairs",                 totals.npu_pairs },
        {        "max_context_tokens",               totals.max_context },
        { "max_tokens_per_cpu_expert", totals.max_tokens_per_cpu_expert },
        {    "cpu_expert_load_excess",    totals.cpu_expert_load_excess }
    };
}

} // namespace

nlohmann::json prediction_report(const adapters::ktransformers::PreparedPrediction & input) {
    using namespace trace_graph;
    using Json = nlohmann::json;
    const auto & source = input.source.context;
    const auto & observations = source.observations();
    auto & selected = input.costs.at(1);
    cost::Queries costs(selected.models, &source);
    auto cells = Json::array();

    // The serial KT source has one complete prefill per request, in client order.
    std::vector<std::size_t> prefill_tokens;
    for (const auto & batch : input.batches)
        if (batch.iteration == 0) prefill_tokens.push_back(batch.query_tokens);
    const auto maximum_query = std::ranges::max(prefill_tokens);

    const auto & envelope = input.resource_envelope;
    for (const auto & target : input.targets) {
        Json resources{
            {                "cpu_threads",                     target.cpu_threads },
            {                 "numa_pools",                      target.numa_pools },
            { "resident_experts_per_layer",                target.resident_experts },
            { "native_cpu_binding_checked", envelope.contains("numa_core_cpu_ids") }
        };
        if (target.cpu_threads % target.numa_pools == 0) resources["threads_per_pool"] = target.cpu_threads / target.numa_pools;
        if (envelope.contains("memory_limit_bytes") && !envelope.at("memory_limit_bytes").is_null())
            resources["host_memory_reserved_bytes"] = envelope.at("memory_limit_bytes");
        if (!envelope.contains("numa_core_cpu_ids"))
            resources["binding_issue"] = "Physical cores per NUMA node were not captured. Recapture the base before recommending this placement.";

        if (target.infeasible) {
            cells.push_back({
                {                  "name",                                                                          target.name },
                {            "deployment",                                                                     input.deployment },
                {         "configuration",                                                                 target.configuration },
                {                "status",                                                                "resource_infeasible" },
                {                 "issue",                                                                   *target.infeasible },
                {         "e2e_predicted",                                                                                false },
                {       "formal_http_sec",                                                                              nullptr },
                { "background_finish_sec",                                                                              nullptr },
                {             "cost_gaps",                                                                        Json::array() },
                {              "coverage",                                                                       Json::object() },
                {      "sampling_context", { { "configuration", target.configuration }, { "max_query_tokens", maximum_query } } },
                {  "resource_reservation",                                                                            resources },
                {           "work_layout",                                                                       Json::object() },
                {              "requests",                                                                        Json::array() },
                {            "node_scale",                                                                        Json::array() },
                {       "generated_nodes",                                                                                    0 },
                {        "executed_nodes",                                                                                    0 },
                {       "generated_edges",                                                                                    0 },
                {        "simulation_sec",                                                                                    0 }
            });
            continue;
        }
        const auto begin = std::chrono::steady_clock::now();
        adapters::ktransformers::Program program(input, target);
        auto result = simulation::ProgramExecution(program, costs, 1, input.node_scale, input.record_graph, input.bottlenecks).run();
        const bool complete = program.complete() && result.cost_gaps.empty();
        auto requests = Json::array();
        std::optional<graph::Time> formal_begin, formal_end;
        for (std::size_t id = 0; id < program.requests().size(); ++id) {
            const auto & request = program.requests()[id];
            Json row{
                {        "request", observations.requests[id].identity },
                {         "formal",   observations.requests[id].formal },
                { "prefill_tokens",              prefill_tokens.at(id) },
                {       "start_ns",                            nullptr },
                {    "response_ns",                            nullptr },
                {       "http_sec",                            nullptr }
            };
            if (request.completed) {
                const auto start = result.execution.starts_ns[*request.start];
                const auto end = result.execution.completions_ns[*request.response];
                row.update({
                    {    "start_ns",               start },
                    { "response_ns",                 end },
                    {    "http_sec", (end - start) / 1e9 }
                });
                if (observations.requests[id].formal) {
                    if (!formal_begin) formal_begin = start;
                    formal_end = end;
                }
                if (result.graph) {
                    row["start_node"] = result.graph->operation_nodes[*request.start].value();
                    row["response_node"] = result.graph->operation_nodes[*request.response].value();
                }
            }
            requests.push_back(std::move(row));
        }
        auto gaps = Json::array();
        for (const auto & gap : result.cost_gaps) {
            Json entry{
                {            "status", cost_status_name(gap.response.status) },
                { "affected_features",        gap.response.affected_features }
            };
            if (const auto * work = std::get_if<planning::Work>(&gap.work)) entry["work"] = work_json(*work);
            gaps.push_back(std::move(entry));
        }
        Json coverage = Json::object();
        for (const auto & [kind, count] : result.coverage) coverage[cost_coverage_name(kind)] = count;
        auto scaling = Json::array();
        for (std::size_t id = 0; id < input.node_scale.size(); ++id)
            scaling.push_back({
                {          "name",                                   input.node_scale[id].name },
                {        "factor",                                 input.node_scale[id].factor },
                { "matched_nodes", result.scale_matches.empty() ? 0 : result.scale_matches[id] }
            });
        const Json sampling{
            {    "configuration", target.configuration },
            { "max_query_tokens",        maximum_query }
        };
        cells.push_back({
            { "name", target.name },
            { "deployment", input.deployment },
            { "configuration", target.configuration },
            { "work_layout",
             { { "cpu_threads", target.cpu_threads },
                { "numa_pools", target.numa_pools },
                { "resident_experts_per_layer", target.resident_experts },
                { "cpu_experts_per_layer", input.batches.front().layers.front().expert_counts.size() - target.resident_experts },
                { "formal_prefill", routing(program.prefill()) },
                { "formal_decode", routing(program.decode()) },
                { "routing", "Base per-layer expert histograms; target routing is not read" },
                { "region_scope", "Complete serial forward includes dense/MoE work and internal CPU/NPU overlap" } } },
            { "sampling_context", sampling },
            { "resource_reservation", resources },
            { "status", complete ? "predicted" : "missing_costs" },
            { "e2e_predicted", complete },
            { "formal_http_sec", complete && formal_begin && formal_end ? Json((*formal_end - *formal_begin) / 1e9) : Json(nullptr) },
            { "background_finish_sec", complete ? Json(result.work_finished_ns / 1e9) : Json(nullptr) },
            { "cost_gaps", std::move(gaps) },
            { "coverage", std::move(coverage) },
            { "time_extrapolation", extrapolation_report(selected.models, result.extrapolation) },
            { "node_scale", std::move(scaling) },
            { "generated_nodes", result.execution.states.size() },
            { "executed_nodes", result.execution.executed },
            { "generated_edges", result.execution.edges },
            { "requests", std::move(requests) },
            { "simulation_sec", std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() }
        });
        if (complete) attach_trajectory(cells.back(), result, *program.requests().back().response);
    }
    std::set<std::string> sources, assumptions;
    for (const auto id : costs.limited_models()) {
        const auto & model = selected.models.model(id);
        sources.insert(model.sources.begin(), model.sources.end());
        assumptions.insert(model.limitations.begin(), model.limitations.end());
    }
    rusage usage{};
    const auto usage_status = getrusage(RUSAGE_SELF, &usage);
    return {
        { "deployment", input.deployment },
        { "resource_envelope", input.resource_envelope },
        { "status", std::ranges::all_of(cells, [](const Json & cell) { return cell.at("e2e_predicted").get<bool>(); }) ? "completed" : "incomplete" },
        { "manifest", input.source.manifest.path.string() },
        { "models", { { "1", input.models_paths.at(1).string() } } },
        { "source_prepare_sec", input.source.read_and_interpret_sec + input.source.build_sec },
        { "source_records_read", std::accumulate(input.source.input_record_counts.begin(), input.source.input_record_counts.end(), std::size_t{}) },
        { "unread_low_level_trace_files", input.source.skipped_files.size() },
        { "source_details_materialized", false },
        { "process_peak_rss_bytes", usage_status == 0 ? Json(usage.ru_maxrss * 1'024) : Json(nullptr) },
        { "selected_models", selected.models.size() },
        { "model_sources", sources },
        { "cost_assumptions", assumptions },
        { "cells", std::move(cells) },
        { "limitations",
         { "Single-NPU eager DeepSeek-V4, prefix expert placement, serial requests without scheduler overlap, radix reuse or deferred experts.",
            "A complete serial forward is closed by stream synchronization. Independent responses include dense, attention, MoE and internal CPU/NPU overlap.",
            "The target uses base routing; numerical changes under different expert placement can change future routing and require independent qualification.",
            "CPU/NUMA counts are bounded by source deployment resources when recorded. Host memory is a container reservation, not a target peak estimate; "
            "changed expert placement has no general device-memory feasibility guarantee.",
            "Per-NUMA native CPU binding is checked only when the base records physical-core topology; older sources retain unverified placement.",
            "Only an identical forward reuses its source response. Other forwards use independent models; frontend residuals remain approximations and no HTTP "
            "time is deleted.",
            "End synchronization and routing observation can perturb timing; semantic execution is not detailed source replay or normal accuracy "
            "evidence." } }
    };
}

} // namespace markov::commands
