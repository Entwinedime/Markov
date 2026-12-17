#include "markov/commands/costs.hpp"
#include "markov/trace_graph/cost/queries.hpp"

#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace markov::commands {

nlohmann::json work_json(const trace_graph::planning::Work & work) {
    return {
        {      "operation",      work.kind.operation },
        { "implementation", work.kind.implementation },
        {   "timing_scope",   work.kind.timing_scope },
        {       "features",            work.features }
    };
}

nlohmann::json extrapolation_report(const trace_graph::cost::Models & models, const trace_graph::cost::Extrapolation & outside) {
    auto report = nlohmann::json::array();
    for (const auto & [id, features] : outside) {
        const auto & model = models.model(id);
        auto ranges = nlohmann::json::object();
        for (const auto & [name, requested] : features) {
            const auto & sampled = model.ranges.at(name);
            ranges[name] = {
                { "sampled",     { sampled.lower, sampled.upper } },
                { "outside", { requested.lower, requested.upper } }
            };
        }
        report.push_back({
            {      "operation",      model.kind.operation },
            { "implementation", model.kind.implementation },
            {   "timing_scope",   model.kind.timing_scope },
            {       "features",         std::move(ranges) }
        });
    }
    return report;
}

const std::string & cost_status_name(trace_graph::cost::Status status) {
    using namespace trace_graph::cost;
    static const std::map<Status, std::string> statuses{
        {                 Status::Ready,                      "ready" },
        {          Status::MissingModel,              "missing_model" },
        {       Status::MissingFeatures,           "missing_features" },
        {         Status::OutsideDomain,             "outside_domain" },
        { Status::UnmeasuredCombination,     "unmeasured_combination" },
        {       Status::InvalidResponse,           "invalid_response" },
        {      Status::UnobservedSource, "unobserved_source_interval" },
        {  Status::UnresolvedSourceWait,     "unresolved_source_wait" },
        {   Status::UnmodeledSourceWork,      "unmodeled_source_work" }
    };
    return statuses.at(status);
}

const std::string & cost_coverage_name(trace_graph::cost::Coverage kind) {
    using namespace trace_graph::cost;
    static const std::map<Coverage, std::string> coverage{
        {   Coverage::SourceRegionResidual, "source_control_residual_approximation" },
        {               Coverage::Measured,                   "measured_work_point" },
        {         Coverage::NewCombination,               "new_feature_combination" },
        {           Coverage::Extrapolated,                          "extrapolated" },
        {          Coverage::SourceService,                 "source_device_service" },
        { Coverage::SourceObservedResponse,              "source_observed_response" },
        {         Coverage::SourceResidual,         "source_residual_approximation" },
        {      Coverage::SourceCpuResidual,     "source_cpu_residual_approximation" },
        {      Coverage::SourceCpuEstimate,                "same_work_cpu_estimate" },
        { Coverage::SourceDispatchResidual,        "source_ready_dispatch_residual" },
        {  Coverage::SourceControlEstimate,  "source_ready_device_control_estimate" }
    };
    return coverage.at(kind);
}

nlohmann::json cost_report(const adapters::CostQueries & queries, const adapters::SelectedCosts & selected) {
    using namespace trace_graph::cost;
    using Json = nlohmann::json;
    if (queries.deployment != selected.deployment) throw std::runtime_error("Selected cost models do not match the requested deployment");

    Queries responses(selected.models);
    auto results = Json::array();
    auto used_models = Json::object();
    std::map<std::string, std::size_t> counts;
    for (std::size_t i = 0; i < queries.work.size(); ++i) {
        const auto & work = queries.work[i];
        const auto & response = responses.query(work);
        ++counts[cost_status_name(response.status)];
        results.push_back({
            {              "work",                                                                                i },
            {         "operation",                                                              work.kind.operation },
            {            "status",                                                cost_status_name(response.status) },
            {       "duration_ns",               response.duration_ns ? Json(*response.duration_ns) : Json(nullptr) },
            {          "coverage", response.coverage ? Json(cost_coverage_name(*response.coverage)) : Json(nullptr) },
            { "affected_features",                                                       response.affected_features },
            {             "model",                           response.model ? Json(*response.model) : Json(nullptr) }
        });
        if (response.model) {
            const auto key = std::to_string(*response.model);
            if (!used_models.contains(key))
                used_models[key] = {
                    {     "sources",     selected.models.model(*response.model).sources },
                    { "limitations", selected.models.model(*response.model).limitations }
                };
        }
    }
    return {
        {               "status",                                                                              "cost_queries_completed" },
        {               "models",                                                                          queries.models_path.string() },
        {      "selected_models",                                                                                selected.models.size() },
        {           "deployment",                                                                                   selected.deployment },
        {              "summary",                                                                                                counts },
        {      "logical_queries",                                                                                  responses.requests() },
        { "distinct_work_points",                                                                               responses.evaluations() },
        { "response_evaluations",                                                                               responses.evaluations() },
        {                 "work",                                                                                    std::move(results) },
        {          "used_models",                                                                                std::move(used_models) },
        {        "e2e_predicted",                                                                                                 false },
        {        "qualification", "Measured work coordinates describe coverage, not held-out accuracy. No target trace or E2E is read." }
    };
}

} // namespace markov::commands
