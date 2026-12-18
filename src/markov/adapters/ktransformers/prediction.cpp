#include "markov/adapters/ktransformers/prediction.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace markov::adapters::ktransformers {
namespace {

using namespace trace_graph;
using Json = nlohmann::json;
constexpr std::size_t qk_k = 256;

std::size_t positive(const Json & raw, const char * name) {
    const auto & value = raw.at(name);
    if (!value.is_number_integer() || value.get<std::int64_t>() <= 0) throw std::runtime_error(std::string(name) + " must be a positive integer");
    return value.get<std::size_t>();
}

std::optional<std::string> binding_issue(const Json & resources, std::size_t threads, std::size_t pools) {
    if (threads % pools) return "KT CPU threads must divide evenly between the native NUMA pools";
    if (resources.empty()) return std::nullopt;
    if (threads > resources.at("cpu_ids").size() || pools > resources.at("numa_nodes").get<std::size_t>())
        return "KT threads or NUMA pools exceed the captured container resources";
    if (!resources.contains("numa_core_cpu_ids")) return std::nullopt;

    const auto allowed = resources.at("cpu_ids").get<std::set<std::size_t>>();
    const auto & topology = resources.at("numa_core_cpu_ids");
    for (std::size_t pool = 0; pool < pools; ++pool) {
        const auto node = std::to_string(pool);
        const auto count = threads / pools;
        if (!topology.contains(node)) return "KT NUMA node " + node + " was not found in the base topology";

        // The native launcher takes a prefix of physical cores. It does not
        // skip disallowed cores or borrow spare cores from another node.
        const auto & cores = topology.at(node);
        std::size_t available = 0;
        while (available < cores.size() && allowed.contains(cores.at(available).get<std::size_t>())) ++available;
        if (count > available)
            return "KT NUMA pool " + node + " needs " + std::to_string(count) + " workers but can bind only " + std::to_string(available)
                   + " leading physical cores. Reduce threads or use more pools.";
    }
    return std::nullopt;
}

} // namespace

PreparedPrediction prepare_prediction(const Json & raw, source::ProfileManifest manifest) {
    const auto deployment = raw.at("deployment");
    if (deployment.at("framework") != "ktransformers" || deployment.at("runtime") != "ascend" || deployment.at("dtype") != "bfloat16"
        || positive(deployment, "tensor_parallel") != 1)
        throw std::runtime_error("KT prediction supports the single-NPU BF16 DeepSeek deployment");
    if (raw.at("kernel_cache_initial_state") != "empty")
        throw std::runtime_error("KT currently preserves the base startup history; only kernel_cache_initial_state=empty is supported");
    std::ifstream stream(manifest.configuration_path.value());
    const auto captured = Json::parse(stream);
    if (captured.at("deployment") != deployment) throw std::runtime_error("KT base belongs to another deployment");
    const auto & model = captured.at("model_configuration");
    const auto & server = captured.at("server").at("arguments");
    if (model.at("model_type") != "deepseek_v4" || server.at("kt_method") != "LLAMAFILE" || server.at("quantization") != "compressed-tensors"
        || !server.at("disable_cuda_graph").get<bool>() || !server.at("disable_overlap_schedule").get<bool>() || !server.at("disable_radix_cache").get<bool>()
        || server.value("kt_max_deferred_experts_per_token", 0) != 0 || server.value("kt_expert_placement_strategy", "prefix") != "prefix")
        throw std::runtime_error("KT rules require eager, serial DeepSeek-V4 with prefix placement and no deferred experts");
    const auto & workload = raw.at("workload");
    const auto & actual = captured.at("workload");
    if (workload.at("requests").size() != actual.at("requests").size() || workload.at("formal_begin_index") != actual.at("formal_begin_index")
        || workload.value("drain_before_formal", false))
        throw std::runtime_error("KT prediction needs the same serial workload and formal boundary as its base");
    for (std::size_t id = 0; id < workload.at("requests").size(); ++id) {
        const auto & request = workload.at("requests")[id];
        const auto & observed = actual.at("requests")[id];
        if ((!request.at("input_ids").is_null() && request.at("input_ids") != observed.at("input_ids"))
            || (request.at("input_ids").is_null() && request.at("prompt") != observed.at("prompt"))
            || request.at("max_new_tokens") != observed.at("max_new_tokens") || !request.at("ignore_eos").get<bool>()
            || request.at("return_logprob").get<bool>())
            throw std::runtime_error("KT input tokens or fixed output count differ from the base workload");
    }
    std::map<std::size_t, SelectedCosts> costs;
    std::map<std::size_t, std::filesystem::path> paths;
    if (raw.at("models").size() != 1 || !raw.at("models").contains("1")) throw std::runtime_error("KT costs require one TP1 model selection");
    auto selected = read_cost_models(raw.at("models").at("1").get<std::string>());
    if (selected.deployment != deployment) throw std::runtime_error("KT independent costs belong to another deployment");
    paths.emplace(1, raw.at("models").at("1").get<std::string>());
    costs.emplace(1, std::move(selected));

    const auto expert_width = positive(model, "moe_intermediate_size");
    if (expert_width % qk_k) throw std::runtime_error("KT expert width does not contain whole LLAMAFILE gate/up blocks");
    const auto expert_blocks = expert_width / qk_k;
    std::vector<PredictionTarget> targets;
    const std::set<std::string> variable{ "kt_cpuinfer", "kt_threadpool_count", "kt_num_gpu_experts" };
    for (const auto & item : raw.at("targets")) {
        if (item.at("deployment") != deployment) throw std::runtime_error("KT targets currently keep TP1 and the same model deployment");
        auto configuration = captured.at("configuration");
        for (const auto & [key, value] : item.at("configuration").items()) {
            if (!variable.contains(key) && (!configuration.contains(key) || configuration.at(key) != value))
                throw std::runtime_error("KT target changes an unsupported execution setting: " + key);
            configuration[key] = value;
        }
        const auto threads = positive(configuration, "kt_cpuinfer");
        const auto pools = positive(configuration, "kt_threadpool_count");
        const auto resident = positive(configuration, "kt_num_gpu_experts");
        auto infeasible = binding_issue(captured.value("resource_envelope", Json::object()), threads, pools);
        if (resident >= positive(model, "n_routed_experts")) infeasible = "KT placement must leave at least one routed expert on CPU";
        else if (expert_width % pools || pools > expert_blocks)
            infeasible = "KT NUMA pools must divide the expert width and each receive a LLAMAFILE quantization block";
        targets.push_back({ item.at("name").get<std::string>(), std::move(configuration), threads, pools, resident, std::move(infeasible) });
    }

    auto source = read_source(std::move(manifest), captured, expert_blocks);
    if (source.source.context.observations().requests.size() != workload.at("requests").size())
        throw std::runtime_error("KT client report does not match the requested workload");
    for (std::size_t id = 0; id < workload.at("requests").size(); ++id) {
        const auto & request = source.source.context.observations().requests[id];
        if (request.identity != "request_" + std::to_string(id) || request.formal != (id >= workload.at("formal_begin_index").get<std::size_t>()))
            throw std::runtime_error("KT request identities or formal boundary do not match the workload");
    }
    for (const auto & batch : source.batches) {
        if (batch.layers.size() != positive(model, "num_hidden_layers")) throw std::runtime_error("KT source does not cover every model layer");
        for (const auto & layer : batch.layers) {
            if (layer.layer >= positive(model, "num_hidden_layers")) throw std::runtime_error("KT observed layer lies outside the model geometry");
            if (layer.expert_counts.size() != positive(model, "n_routed_experts"))
                throw std::runtime_error("KT observed expert count disagrees with the model geometry");
        }
    }
    return { std::move(source.source),
             std::move(source.batches),
             std::move(source.request_tails),
             expert_blocks,
             deployment,
             std::move(costs),
             std::move(paths),
             std::move(targets),
             read_node_scale(raw.value("node_scale", Json::array())),
             raw.value("record_graph", false),
             raw.value("bottlenecks", true),
             captured.value("resource_envelope", Json::object()) };
}

void Program::start(planning::ProgramRuntime & runtime) {
    planning::PlannedMutation mutation{ 0, {}, {} };
    const auto & source = input_.source.context.observations();
    const auto client_delay = [](const planning::PlannedOperation & operation) { return std::holds_alternative<planning::SourceClientDelay>(operation.cost); };

    const auto append = [&](planning::PlannedOperation operation) {
        const auto id = runtime.next_node() + mutation.operations.size();
        if (!mutation.operations.empty()) {
            const bool client = client_delay(operation) || client_delay(mutation.operations.back());
            mutation.dependencies.push_back({ id - 1, id, client ? graph::EdgeKind::ClientOrder : graph::EdgeKind::DataDependency });
        }

        mutation.operations.push_back(std::move(operation));
        return id;
    };

    const auto frontend = [&](std::size_t index, std::size_t request) {
        const auto & observation = source.cost_observations[index];
        planning::PlannedOperation operation{ 0, std::cref(observation.work) };

        // Caller work and waiting share a source interval. Preserve its full
        // duration without claiming exclusive use of the forward resource.
        operation.delay = true;
        operation.source_cost = index;
        operation.position = planning::OperationPosition{ request, observation.iteration, observation.participant, observation.port };
        append(std::move(operation));
    };

    requests_.resize(source.requests.size());
    std::size_t batch_index = 0;
    for (std::size_t id = 0; id < source.requests.size(); ++id) {
        if (id)
            append({
                0,
                planning::SourceClientDelay{ id, planning::ClientInterval::BetweenRequests }
            });
        requests_[id].start = append({ 0, planning::Boundary{} });
        append({
            0,
            planning::SourceClientDelay{ id, planning::ClientInterval::Ingress }
        });

        while (batch_index < input_.batches.size() && input_.batches[batch_index].request == source.requests[id].identity) {
            const auto & batch = input_.batches[batch_index++];
            frontend(batch.frontend_cost, id);

            auto & totals = batch.iteration == 0 ? prefill_ : decode_;
            work_.push_back(batch.forward_work(target_.resident_experts,
                                               target_.cpu_threads,
                                               target_.numa_pools,
                                               input_.expert_blocks,
                                               source.requests[id].formal ? &totals : nullptr));
            planning::PlannedOperation operation{ 0, std::cref(work_.back()) };
            operation.source_cost = batch.source_cost;
            operation.position = planning::OperationPosition{ id, batch.iteration, 0, "forward" };
            append(std::move(operation));
        }

        frontend(input_.request_tails[id], id);
        append({
            0,
            planning::SourceClientDelay{ id, planning::ClientInterval::Egress }
        });
        planning::PlannedOperation response{ 0, planning::Boundary{} };
        response.completion = simulation::Action{ 0, id };
        requests_[id].response = append(std::move(response));
    }
    runtime.submit(std::move(mutation));
}

void Program::on_event(planning::ProgramRuntime &, const simulation::Event & event) { requests_.at(event.action.subject).completed = true; }

bool Program::complete() const {
    return std::ranges::all_of(requests_, [](const RequestResult & request) { return request.completed; });
}

} // namespace markov::adapters::ktransformers
