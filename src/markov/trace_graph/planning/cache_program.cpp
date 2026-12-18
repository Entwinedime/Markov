#include "markov/trace_graph/planning/cache_program.hpp"

#include "markov/trace_graph/planning/compute_plan.hpp"
#include "markov/trace_graph/planning/compute_program.hpp"
#include "markov/trace_graph/source/regions.hpp"

#include <algorithm>
#include <functional>
#include <set>
#include <stdexcept>
#include <utility>

namespace markov::trace_graph::planning {

CacheProgram::CacheProgram(const source::SourceContext & source, std::size_t page_tokens, CacheConfig config, CacheBackend backend,
                           std::optional<StorageConfig> storage, std::optional<KernelCacheInitial> kernel_cache_initial, std::optional<RegionBackend> regions,
                           std::optional<BandwidthLimits> bandwidth)
    : source_(source),
      page_tokens_(page_tokens),
      cache_(config),
      backend_(std::move(backend)),
      preparations_(kernel_cache_initial),
      regions_(std::move(regions)),
      region_preparation_(kernel_cache_initial),
      running_(source.observations().requests.size()),
      requests_(source.observations().requests.size()) {
    if (bandwidth) {
        if (!regions_ || !storage) throw std::runtime_error("Bandwidth admission currently requires regional execution with file storage");
        bandwidth_.emplace(*bandwidth, backend_.participants, compute_resource_begin(storage.has_value()) + 2 * backend_.participants);
    }
    if (std::ranges::any_of(source.observations().requests, [](const source::RequestWindow & request) { return !request.received || !request.sent; })) {
        issue_ = "request_boundaries_unavailable";
        return;
    }
    for (std::size_t request = 0; request < requests_.size(); ++request) {
        std::set<std::size_t> callers;
        std::map<std::size_t, std::size_t> ranked_callers;
        for (const auto frame : source.request_frames(source.observations().requests[request].identity)) {
            const auto operations = source.frame_operations(frame);
            if (!operations.empty()) callers.insert(source.observations().work_observations[operations.front()].resource);
            if (regions_) {
                const auto * result = source.frame_result(frame);
                const auto rank = source.observations().compute_frames[frame].participant;
                if (result && rank) ranked_callers.emplace(*rank, result->run.resource);
            }
            if (regions_ && source.observations().compute_frames[frame].phase == Phase::Prefill) {
                const auto * result = source.frame_result(frame);
                const auto gap = source.regions().frame(frame).before_preparation;
                if (result && gap) running_[request].admission_gaps.try_emplace(result->run.resource, *gap);
            }
        }
        if (regions_ && !regions_->transfer_source_control) {
            callers.clear();
            running_[request].admission_gaps.clear();
            for (std::size_t rank = 0; rank < backend_.participants; ++rank) callers.insert(source.observations().resources.size() + rank);
        }
        if (callers.size() != backend_.participants) {
            issue_ = "request_caller_resources_unavailable";
            return;
        }
        if (regions_ && regions_->transfer_source_control) {
            for (std::size_t rank = 0; rank < backend_.participants; ++rank) {
                if (!ranked_callers.contains(rank)) {
                    issue_ = "request_participant_identity_unavailable";
                    return;
                }
                running_[request].callers.push_back(ranked_callers.at(rank));
            }
        }
        else running_[request].callers.assign(callers.begin(), callers.end());
        if (regions_ && regions_->transfer_source_control && running_[request].admission_gaps.size() != callers.size()) {
            issue_ = "request_admission_regions_unavailable";
            return;
        }
    }
    if (storage)
        storage_.emplace(cache_,
                         source.observations().token_paths,
                         page_tokens_,
                         backend_.bytes_per_token,
                         backend_.participants,
                         base_resource_count() + 2 * backend_.participants,
                         requests_.size(),
                         *storage,
                         backend_.storage,
                         bandwidth_ ? &*bandwidth_ : nullptr);
}

bool CacheProgram::make_host_room(std::size_t pages) {
    if (cache_.available_pages(Tier::Host) < pages) host_evicted_pages_ += cache_.evict_host_pages(pages);
    return cache_.available_pages(Tier::Host) >= pages;
}

ComputeStats CacheProgram::compute_stats() const {
    auto stats = compute_stats_;
    for (const auto & running : running_)
        if (running.compute) stats.add(running.compute->stats());
    return stats;
}

bool CacheProgram::submit(ProgramRuntime & runtime, PlannedMutation mutation) {
    if (cause_) {
        const auto begin = runtime.next_node();
        std::vector<bool> has_input(mutation.operations.size(), false);
        for (const auto & edge : mutation.dependencies)
            if (edge.from >= begin) has_input[edge.to - begin] = true;
        for (std::size_t id = 0; id < has_input.size(); ++id) {
            if (!has_input[id]) mutation.dependencies.push_back({ *cause_, begin + id, graph::EdgeKind::DataDependency });
        }
    }
    return runtime.submit(std::move(mutation)).has_value();
}

bool CacheProgram::copy(ProgramRuntime & runtime, TransferId transfer, RadixId node, CopyKind kind, std::size_t pages, bool evict_after, std::size_t request) {
    if (regions_) return region_copy(runtime, transfer, node, kind, pages, evict_after, request);
    if (kind == CopyKind::Backup && evict_after) return eviction_backup(runtime, transfer, node, pages, request);
    const double page_bytes = page_tokens_ * backend_.bytes_per_token;
    const Work work{
        kind == CopyKind::Load ? backend_.load : backend_.backup,
        { { "bytes", pages * page_bytes }, { "operations", 1 }, { "page_bytes", page_bytes } }
    };
    const auto begin = runtime.next_node();
    copies_.emplace(transfer,
                    PendingCopy{ node,
                                 evict_after,
                                 kind,
                                 pages,
                                 request,
                                 begin + backend_.participants,
                                 kind == CopyKind::Backup ? cache_.tree().nodes()[node].pages : std::vector<PrefixId>{} });
    PlannedMutation mutation{ 0, {}, {} };
    for (std::size_t rank = 0; rank < backend_.participants; ++rank) {
        const auto resource = base_resource_count() + 2 * rank + (kind == CopyKind::Load ? 0 : 1);
        mutation.operations.push_back({ resource, std::cref(work) });
        const auto previous = queues_.native.find(resource);
        if (previous != queues_.native.end()) mutation.dependencies.push_back({ previous->second, begin + rank, graph::EdgeKind::ResourceOrder });
        mutation.dependencies.push_back({ begin + rank, begin + backend_.participants, graph::EdgeKind::DataDependency });
    }
    mutation.operations.push_back({ 0, Boundary{}, action(ActionKind::CopyDone, transfer) });
    const auto submitted = submit(runtime, std::move(mutation));
    if (submitted) {
        for (std::size_t rank = 0; rank < backend_.participants; ++rank)
            queues_.native[base_resource_count() + 2 * rank + (kind == CopyKind::Load ? 0 : 1)] = begin + rank;
        kind == CopyKind::Load ? ++loads_ : ++backups_;
        copy_frontier_[kind == CopyKind::Load ? 0 : 1] = begin + backend_.participants;
    }
    return submitted;
}

CacheProgram::RoomStatus CacheProgram::make_device_room(ProgramRuntime & runtime, std::size_t pages) {
    if (eviction_) {
        const auto requested = eviction_->requested_pages;
        eviction_.reset();

        // Native allocation retries once after this batch, without rescanning
        // candidates that only became reclaimable while the copies finished.
        return cache_.available_pages(Tier::Device) >= requested ? RoomStatus::Ready : RoomStatus::Unavailable;
    }
    if (cache_.available_pages(Tier::Device) >= pages) return RoomStatus::Ready;
    std::size_t reclaiming = 0;
    std::vector<graph::NodeId> backups;
    std::vector<RadixId> selected;
    for (const auto node : cache_.eviction_order(Tier::Device)) {
        // Native eviction receives the whole allocation request, not its deficit.
        if (reclaiming >= pages) break;
        const auto node_pages = cache_.tree().nodes()[node].pages.size();
        const auto outcome = cache_.evict_device(node, selected);
        if (outcome == Eviction::Removed) {
            ++device_evictions_;
            reclaiming += node_pages;
        }
        else if (outcome == Eviction::Deferred) {
            selected.push_back(node);
            reclaiming += node_pages;
        }
        else if (outcome == Eviction::BackupRequired && make_host_room(cache_.tree().nodes()[node].pages.size())) {
            const auto started = cache_.begin_backup(node);
            if (started.status == CopyStatus::Started) {
                if (!copy(runtime, *started.transfer, node, CopyKind::Backup, started.pages, true, request_)) return RoomStatus::Waiting;
                reclaiming += started.pages;
                selected.push_back(node);
                backups.push_back(copies_.at(*started.transfer).completion.value());
            }
        }
    }
    if (!backups.empty()) {
        eviction_ = EvictionBatch{ pages, std::move(selected) };
        const auto end = runtime.next_node();
        PlannedMutation batch{ 0, { { 0, Boundary{}, action(ActionKind::EvictionDone, request_) } }, {} };
        for (const auto completion : backups) batch.dependencies.push_back({ completion, end, graph::EdgeKind::DataDependency });
        submit(runtime, std::move(batch));
        return RoomStatus::Waiting;
    }
    if (cache_.available_pages(Tier::Device) >= pages) return RoomStatus::Ready;
    return RoomStatus::Unavailable;
}

void CacheProgram::finish_compute(ProgramRuntime & runtime, std::size_t request) {
    auto & running = running_[request];
    if (!running.compute || !running.compute->complete()) return;
    for (const auto & [iteration, group] : running.release_groups)
        if (!release_groups_[group].completed) return;
    if (!requests_[request].response) commit(runtime, request);
    if (running.final_publication && (!running.final_insertion || running.final_insertion->completed)) publish_result(runtime, request);

    // A response does not release storage still used by in-flight work.
    cache_.release(*running.buffer);
    running.buffer.reset();
    if (running.pin) {
        cache_.unpin_device(*running.pin);
        running.pin.reset();
    }
    requests_[request].work_completed = cause_;
    requests_[request].new_preparation = running.compute->stats().new_preparation;
    compute_stats_.add(running.compute->stats());
    running.compute.reset();
    if (request_ == requests_.size() && std::ranges::none_of(running_, [](const RunningRequest & current) { return bool(current.compute); })) controller_turn();
}

void CacheProgram::start(ProgramRuntime & runtime) { advance(runtime); }

void CacheProgram::begin_request(ProgramRuntime & runtime, bool drain) {
    const auto resource = source_.client_resource();
    const auto begin = runtime.next_node();
    PlannedMutation mutation{
        0,
        { { resource, Boundary{} }, { resource, SourceClientDelay{ request_, ClientInterval::Ingress }, action(ActionKind::Received, request_) } },
        { { begin, begin + 1, graph::EdgeKind::ClientOrder } }
    };

    // Client preparation and background drain overlap after the prior response.
    if (client_pacing_) mutation.dependencies.push_back({ *client_pacing_, begin, graph::EdgeKind::ClientOrder });
    if (drain) {
        for (const auto tail : copy_frontier_)
            if (tail) mutation.dependencies.push_back({ *tail, begin, graph::EdgeKind::Synchronization });
        if (storage_)
            for (const auto tail : storage_->completion_frontier())
                if (tail) mutation.dependencies.push_back({ *tail, begin, graph::EdgeKind::Synchronization });
    }
    if (!submit(runtime, std::move(mutation))) return;
    requests_[request_].start = begin;
    requests_[request_].arrived = begin + 1;
    request_stage_ = RequestStage::Ingress;
    waiting_ = false;
}

void CacheProgram::respond(ProgramRuntime & runtime, std::size_t request) {
    const auto resource = source_.client_resource();
    const auto response = runtime.next_node();
    if (!submit(runtime, { 0, { { resource, SourceClientDelay{ request, ClientInterval::Egress }, action(ActionKind::ResponseDone, request) } }, {} })) return;
    requests_[request].response = response;
    request_stage_ = RequestStage::Response;
    waiting_ = false;
}

void CacheProgram::wait_for_progress(ProgramRuntime & runtime) {
    // Write-back eviction synchronizes its copies inside the caller turn.
    if (eviction_ && !eviction_->completed) return;
    // Retain admission until load submission can hand the caller to input setup.
    if (regions_ && std::ranges::any_of(copies_, [](const auto & copy) { return copy.second.kind == CopyKind::Load; })) return;
    // A blocked admission yields the caller so older results can release space.
    for (const auto caller : running_[request_].callers) queues_.callers.release(runtime, caller, 0, *cause_);
    running_[request_].admission.clear();
    running_[request_].queried = false;
    request_stage_ = RequestStage::Waiting;
}

void CacheProgram::poll_prefetch(ProgramRuntime & runtime) {
    auto & running = running_[request_];
    running.poll_returns.clear();
    running.poll_started_ns = runtime.now_ns();
    running.admission.clear();
    ++requests_[request_].prefetch_poll_rounds;
    request_stage_ = RequestStage::PrefetchPolling;
    waiting_ = false;

    // Let older result/backup calls use their CPU turn before another idle
    // iteration. Worker progress never grants a fresh scheduler turn itself.
    for (const auto caller : running.callers) queues_.callers.release(runtime, caller, 0, *cause_);
    for (std::size_t rank = 0; rank < running.callers.size(); ++rank)
        queues_.callers.acquire(runtime, running.callers[rank], 0, action(ActionKind::PollGranted, request_ * backend_.participants + rank), cause_);
}

void CacheProgram::advance(ProgramRuntime & runtime) {
    if (issue_ || (eviction_ && !eviction_->completed) || request_ == requests_.size()) return;
    waiting_ = true;
    if (request_stage_ == RequestStage::BeforeStart) {
        if (std::ranges::none_of(running_, [](const RunningRequest & request) { return bool(request.compute); })) controller_turn();
        const auto & barriers = source_.observations().workload_barriers;
        const auto drain = std::ranges::any_of(barriers, [&](const source::WorkloadBarrier & barrier) { return barrier.before_request == request_; });
        const bool pending_compute = std::ranges::any_of(running_, [](const RunningRequest & request) {
            return request.compute || request.final_publication || request.prefix_publication;
        });
        if (drain && (pending_compute || !copies_.empty() || (storage_ && !storage_->idle()))) return;
        begin_request(runtime, drain);
        return;
    }
    if (request_stage_ == RequestStage::Waiting) {
        request_stage_ = RequestStage::Admitting;
        for (const auto caller : running_[request_].callers)
            queues_.callers.acquire(runtime, caller, 0, action(ActionKind::AdmissionGranted, request_), cause_);
        return;
    }
    if (request_stage_ != RequestStage::Active) return;
    if (running_[request_].pin) {
        cache_.unpin_device(*running_[request_].pin);
        running_[request_].pin.reset();
    }
    if (host_pin_) {
        cache_.unpin_host(*host_pin_);
        host_pin_.reset();
    }
    const auto & observed = source_.observations();
    const auto & request = observed.requests[request_];
    const auto & tokens = observed.request_tokens.at(request.identity);
    const auto lookup = observed.token_paths.pages(tokens.lookup_input.value().path, page_tokens_);
    const auto matched = cache_.match(lookup);
    if (!running_[request_].queried) {
        query(runtime, lookup, matched);
        return;
    }
    if (storage_) {
        if (storage_->begin_prefetch(runtime, request_, lookup, matched, running_[request_].callers, cause_)) {
            request_stage_ = RequestStage::PrefetchIssuing;
            return;
        }
        const auto progress = storage_->check_prefetch(runtime, request_, cause_);
        if (progress == PrefetchCheck::Pending) {
            poll_prefetch(runtime);
            return;
        }
        if (progress == PrefetchCheck::Finalizing) {
            request_stage_ = RequestStage::PrefetchFinalizing;
            return;
        }
    }
    running_[request_].pin = matched.device;
    cache_.pin_device(*running_[request_].pin);

    // A pending host copy is not yet readable. Its completion re-enters this
    // decision; it cannot be converted into a zero-cost host hit.
    const auto host_pages = cache_.page_count(matched.host), device_pages = cache_.page_count(matched.device);
    if (!running_[request_].load_failed && host_pages > device_pages && (host_pages - device_pages) * page_tokens_ >= backend_.minimum_load_tokens) {
        // Protect the host source before device eviction can allocate another
        // backup and reclaim host pages. The transfer takes over this pin.
        host_pin_ = matched.host;
        cache_.pin_host(*host_pin_);
        if (cache_.ready_layers(matched.host, Tier::Host) != backend_.layers) {
            wait_for_progress(runtime);
            return;
        }
        const auto room = make_device_room(runtime, host_pages - device_pages);
        if (room == RoomStatus::Unavailable) {
            decline_load(runtime, matched);
            return;
        }
        if (room == RoomStatus::Waiting) {
            wait_for_progress(runtime);
            return;
        }
        const auto started = cache_.begin_load(matched.host);
        if (started.status == CopyStatus::SourceNotReady) {
            wait_for_progress(runtime);
            return;
        }
        if (started.status == CopyStatus::Started) {
            cache_.unpin_host(*host_pin_);
            host_pin_.reset();
            if (!copy(runtime, *started.transfer, matched.host, CopyKind::Load, started.pages, false, request_)) return;

            auto ancestor = matched.host;
            while (ancestor != 0 && cache_.node(ancestor).device->producer == *started.transfer) ancestor = cache_.tree().nodes()[ancestor].parent;
            const auto active_pages = (observed.token_paths.length(tokens.committed.value().path) + page_tokens_ - 1) / page_tokens_;

            // Existing capacity permits CPU setup after each local return;
            // reclamation or another unpublished prefix keeps the waiting path.
            if (regions_ && cache_.available_pages(Tier::Device) >= active_pages - host_pages
                && cache_.prefix_ready_layers(ancestor, Tier::Device) == backend_.layers) {
                admit(runtime, matched.host, &copies_.at(*started.transfer));
                return;
            }
            wait_for_progress(runtime);
            return;
        }
    }
    if (cache_.prefix_ready_layers(matched.device, Tier::Device) != backend_.layers) {
        wait_for_progress(runtime);
        return;
    }
    admit(runtime, matched.device);
}

void CacheProgram::admit(ProgramRuntime & runtime, RadixId prefix, const PendingCopy * load) {
    auto & running = running_[request_];
    const auto & observed = source_.observations();
    const auto & tokens = observed.request_tokens.at(observed.requests[request_].identity);
    const auto device_pages = cache_.page_count(prefix);
    const auto committed_tokens = observed.token_paths.length(tokens.committed.value().path);
    const auto active_pages = (committed_tokens + page_tokens_ - 1) / page_tokens_;
    const auto query_tokens = observed.token_paths.length(tokens.prompt.value().path) - device_pages * page_tokens_;
    const auto allocation_pages = (query_tokens + page_tokens_ - 1) / page_tokens_ + backend_.prefill_allocation_extra_pages;

    // The native prefill allocator checks query length plus its page headroom,
    // even when the exact extension would fit. Reclamation changes later hits.
    const auto required = std::max(active_pages - device_pages, allocation_pages);
    const auto room = make_device_room(runtime, required);
    if (room != RoomStatus::Ready) {
        const bool pending_compute = std::ranges::any_of(running_, [](const RunningRequest & request) {
            return request.compute || request.final_publication || request.prefix_publication;
        });
        // File workers cannot grant an extra synchronous allocator retry.
        if (room == RoomStatus::Unavailable && copies_.empty() && !pending_compute) {
            issue_ = "device_capacity_unavailable";
            shortfall_ = CacheShortfall{ request_,
                                         required,
                                         cache_.available_pages(Tier::Device),
                                         cache_.available_pages(Tier::Host),
                                         storage_ ? storage_->pending_write_pages() : 0,
                                         storage_ ? storage_->undrained_write_count() : 0,
                                         storage_ ? storage_->reserved_read_pages() : 0 };
        }
        wait_for_progress(runtime);
        return;
    }
    if (running.pin != prefix) {
        cache_.unpin_device(*running.pin);
        cache_.pin_device(prefix);
        running.pin = prefix;
    }
    running.buffer = cache_.reserve_request(active_pages - device_pages).value();
    requests_[request_].device_hit_pages = device_pages;
    requests_[request_].prefill_tokens = query_tokens;
    waiting_ = false;
    compute(runtime, load);
}

void CacheProgram::query(ProgramRuntime & runtime, std::span<const PrefixId> lookup, const CacheMatch & matched) {
    const auto & observed = source_.observations();
    const auto & request = observed.requests[request_];
    std::vector<Work> copies;
    for (const auto & copy : matched.index_copies)
        copies.push_back({
            { "cache.index_clone", {}, {} },
            { { "pages", copy.pages }, { "host", copy.tier == Tier::Host ? 1 : 0 } }
        });
    std::size_t segments = 0;
    for (auto node = matched.device; node != 0; node = cache_.tree().nodes()[node].parent)
        if (cache_.node(node).device) ++segments;
    const std::vector<Work> match{
        { { "cache.index_match", {}, {} }, { { "pages", cache_.page_count(matched.device) }, { "input_tensors", segments } } }
    };
    auto & running = running_[request_];
    running.query_submissions.clear();
    request_stage_ = RequestStage::Querying;
    requests_[request_].query_index_copies += copies.size();
    if (regions_) {
        if (!regions_->transfer_source_control && backend_.participants > 1 && !running.broadcast_done) {
            const auto prompt_tokens = observed.token_paths.length(observed.request_tokens.at(request.identity).prompt.value().path);
            const Work broadcast{
                { "control.broadcast.prefill",                               regions_->implementation,                          "controller_group_response" },
                {           { "requests", 1 }, { "input_tokens", static_cast<double>(prompt_tokens) }, { "page_tokens", static_cast<double>(page_tokens_) } }
            };
            PlannedMutation mutation{ 0, { { running.callers.front(), std::cref(broadcast), action(ActionKind::BroadcastDone, request_), true } }, {} };
            if (runtime.records_positions()) mutation.operations.front().position = OperationPosition{ request_, 0, 0, "broadcast" };
            submit(runtime, std::move(mutation));
            request_stage_ = RequestStage::Broadcasting;
            return;
        }
        const auto issued = storage_ ? storage_->begin_prefetch(runtime, request_, lookup, matched, running.callers, cause_) : std::nullopt;
        const auto begin = runtime.next_node();
        const auto prompt_tokens = source_.observations().token_paths.length(source_.observations().request_tokens.at(request.identity).prompt.value().path);
        const Work control_work{
            { "control.before_prepare.prefill", regions_->implementation, "controller_group_response" },
            { { "query_tokens", static_cast<double>(prompt_tokens) },
             { "context_tokens", static_cast<double>(prompt_tokens) },
             { "page_tokens", static_cast<double>(page_tokens_) },
             { "batch_size", 1 } }
        };
        PlannedMutation mutation{ 0, {}, {} };
        std::optional<graph::NodeId> group_control;
        if (!regions_->transfer_source_control && !running.frontend_control_complete) {
            group_control = begin;
            mutation.operations.push_back({ running.callers.front(), std::cref(control_work), std::nullopt, true });
            if (runtime.records_positions()) mutation.operations.front().position = OperationPosition{ request_, 0, std::nullopt, "before_prepare" };
            if (issued) mutation.dependencies.push_back({ *issued, begin, graph::EdgeKind::DataDependency });
        }

        // With transferred admission costs, callers are already in rank order.
        for (std::size_t rank = 0; rank < running.callers.size(); ++rank) {
            const auto caller = running.callers[rank];
            const auto node = begin + mutation.operations.size();
            PlannedOperation control{ caller, Boundary{}, action(ActionKind::QuerySubmitted, request_) };
            if (const auto gap = running.admission_gaps.find(caller); gap != running.admission_gaps.end()) {
                control.cost = SourceRegionGap{ gap->second };
                if (runtime.records_positions()) control.position = OperationPosition{ request_, 0, rank, "before_prepare" };
            }
            mutation.operations.push_back(std::move(control));
            if (group_control) mutation.dependencies.push_back({ *group_control, node, graph::EdgeKind::DataDependency });
            else if (issued) mutation.dependencies.push_back({ *issued, node, graph::EdgeKind::DataDependency });
            mutation.operations.push_back({ caller, Boundary{}, action(ActionKind::QueryDone, request_) });
            mutation.dependencies.push_back({ node, node + 1, graph::EdgeKind::DataDependency });
        }

        // Keep the first control residual before admission, where prefetch can
        // progress. RegionCompute must not charge that same interval again.
        if (submit(runtime, std::move(mutation))) {
            pending_queries_ += running.callers.size();
            compute_stats_.source_cpu_gaps += running.admission_gaps.size();
            running.admission_gaps.clear();
            running.frontend_control_complete = true;
        }
        return;
    }
    for (const auto frame_id : source_.request_frames(request.identity)) {
        const auto & frame = observed.compute_frames[frame_id];
        if (frame.phase != Phase::Prefill) continue;
        if (frame.requests.size() != 1 || frame.sequence_tokens.size() != 1 || !frame.query_tokens || frame.query_tokens->size() != 1) {
            issue_ = "unsupported_compute_frame";
            return;
        }
        const auto sequences = source_.lookup_sequences(frame_id);
        const auto operations = source_.frame_operations(frame_id);
        if (sequences.size() != 2 || operations.empty() || !source_.compute_resources(operations.front())) {
            issue_ = "cache_lookup_recipe_or_queues_unavailable";
            return;
        }
        const FrameInput input{ frame.query_tokens->front(), frame.query_tokens->front(), frame.sequence_tokens.front(), 1, static_cast<double>(page_tokens_) };
        NativePlan plan;
        for (std::size_t at = 0; at < sequences.size(); ++at) {
            const auto & site = source_.sequence(sequences[at]);
            auto calls = site.observation.definition->describe(Phase::Prefill, input, at == 0 ? copies : match);
            if (calls.issue) {
                issue_ = calls.issue;
                return;
            }
            auto placement = site.resources.unique_resources();
            if (!placement) {
                if (!site.resources.workers.empty() || !site.resources.devices.empty()) {
                    issue_ = "cache_lookup_queues_ambiguous";
                    return;
                }
                placement = source_.compute_resources(operations.front());
            }
            source_.bind_native_sources(sequences[at], calls.calls, *placement);
            if (!plan.extend(calls, *placement, preparations_)) {
                issue_ = "kernel_cache_initial_state_unavailable";
                return;
            }
        }
        const auto begin = runtime.next_node();
        const NativeEvents events{ action(ActionKind::QueryDone, request_), action(ActionKind::QuerySubmitted, request_) };
        if (!runtime.submit(plan.mutation(0, begin, events, cause_, queues_.native))) return;
        for (const auto & [resource, node] : plan.frontier(begin)) queues_.native[resource] = node;
        requests_[request_].query_operations += plan.operations();
        ++pending_queries_;
    }
}

void CacheProgram::compute(ProgramRuntime & runtime, const PendingCopy * load) {
    const auto & observed = source_.observations();
    const auto & request = observed.requests[request_];
    const auto frames = source_.request_frames(request.identity);
    if (frames.empty()) {
        issue_ = "missing_compute_frames";
        return;
    }
    if (std::ranges::none_of(frames, [&](source::Index frame) { return observed.compute_frames[frame].phase == Phase::Prefill; })) {
        issue_ = "missing_prefill_frame";
        return;
    }
    const auto & tokens = observed.request_tokens.at(request.identity);
    std::vector<FrameCompute> plans;
    std::vector<RegionFrame> region_frames;
    plans.reserve(frames.size());
    for (const auto frame_id : frames) {
        const auto & frame = observed.compute_frames[frame_id];
        if (frame.requests.size() != 1 || frame.sequence_tokens.size() != 1 || !frame.query_tokens || frame.query_tokens->size() != 1) {
            issue_ = "unsupported_compute_frame";
            return;
        }
        const double query = frame.phase == Phase::Prefill ? requests_[request_].prefill_tokens : frame.query_tokens->front();
        if (regions_ && frame.phase == Phase::Prefill && query > regions_->maximum_prefill_tokens) {
            issue_ = "target_requires_prefill_chunking";
            return;
        }
        const double context = frame.phase == Phase::Prefill ? observed.token_paths.length(tokens.prompt.value().path) : frame.sequence_tokens.front();
        const FrameInput variables{ query, query, context, 1, static_cast<double>(page_tokens_) };
        if (regions_) {
            std::optional<Work> consumer;
            if (load || requests_[request_].loaded_pages > 0)
                consumer = Work{ regions_->load_consumer, { { "events", backend_.layers * regions_->event_waits_per_layer } } };
            if (regions_->transfer_source_control) {
                const auto rank = frame.participant.value();
                region_frames.push_back({ frame_id, variables, rank, running_[request_].callers.at(rank), std::move(consumer) });
            }
            else if (frame.participant == std::optional<std::size_t>(0)) {
                // Fixed serial requests have one logical phase sequence. The
                // target deployment creates its ranks; source rank count is evidence only.
                for (std::size_t rank = 0; rank < backend_.participants; ++rank)
                    region_frames.push_back({ frame_id, variables, rank, running_[request_].callers.at(rank), consumer });
            }
        }
        else plans.push_back({ frame_id, variables, project_compute(source_, frame_id, variables) });
    }

    auto & compute = running_[request_].compute;
    const auto caller_ready = load ? std::span<const graph::NodeId>(load->caller_returns) : std::span<const graph::NodeId>{};
    const auto data_ready = load ? std::span<const graph::NodeId>(load->copy_completions) : std::span<const graph::NodeId>{};
    if (regions_)
        compute = std::make_unique<RegionCompute>(source_,
                                                  std::move(region_frames),
                                                  *regions_,
                                                  compute_resource_begin(),
                                                  region_preparation_,
                                                  queues_,
                                                  *this,
                                                  request_,
                                                  caller_ready,
                                                  data_ready);
    else
        compute = std::make_unique<ComputeProgram>(source_,
                                                   std::move(plans),
                                                   compute_resource_begin(),
                                                   preparations_,
                                                   queues_,
                                                   ComputeScope::Request,
                                                   ComputeProgram::first_owner + request_,
                                                   this,
                                                   request_);
    if (compute->issue()) {
        issue_ = compute->issue();
        for (const auto caller : running_[request_].callers) queues_.callers.release(runtime, caller, 0, *cause_);
        return;
    }
    // Admission and a data producer from an older request are separate causes.
    const auto ready = runtime.next_node();
    if (!submit(runtime, { 0, { { 0, Boundary{} } }, { { *requests_[request_].received, ready, graph::EdgeKind::ResourceOrder } } })) return;
    compute->start(runtime, ready, 0);
}

void CacheProgram::publish_prefill_prefix(ProgramRuntime & runtime, std::size_t request) {
    const auto & observed = source_.observations();
    const auto & tokens = observed.request_tokens.at(observed.requests[request].identity);
    const auto prompt = observed.token_paths.pages(tokens.prompt.value().path, page_tokens_);
    const auto leaf = cache_.commit_device(prompt, *running_[request].buffer).node;
    cache_.unpin_device(*running_[request].pin);
    running_[request].pin = leaf;
    cache_.pin_device(leaf);
    requests_[request].prefill_prefix_published = cause_;
    backup_prefix(runtime, leaf, request);
}

void CacheProgram::backup_prefix(ProgramRuntime & runtime, RadixId leaf, std::size_t request) {
    std::vector<RadixId> path;
    for (auto node = leaf; node != 0; node = cache_.tree().nodes()[node].parent) path.push_back(node);
    for (auto at = path.rbegin(); at != path.rend(); ++at) {
        if (!cache_.backup_required(*at) || !make_host_room(cache_.tree().nodes()[*at].pages.size())) continue;
        const auto started = cache_.begin_backup(*at);
        if (started.status == CopyStatus::Started && !copy(runtime, *started.transfer, *at, CopyKind::Backup, started.pages, false, request)) return;
    }
}

void CacheProgram::commit(ProgramRuntime & runtime, std::size_t request) {
    auto & running = running_[request];
    const auto & observed = source_.observations();
    const auto & tokens = observed.request_tokens.at(observed.requests[request].identity);
    const auto committed = observed.token_paths.pages(tokens.committed.value().path, page_tokens_);
    if (!running.final_insertion) {
        if (!running.outputs_ready && !running.compute->complete()) running.final_publication = cache_.begin_device_publication();
        running.committed = cache_.commit_device(committed, *running.buffer, running.final_publication).node;
    }
    if (running.final_publication) requests_[request].deferred_kv_pages = cache_.publication_pages(*running.final_publication);
    // Existing ready pages need no dependency on an extra in-flight frame.
    if (running.final_publication && requests_[request].deferred_kv_pages == 0 && !running.final_insertion) {
        cache_.publish_all(*running.final_publication);
        cache_.acknowledge(*running.final_publication);
        running.final_publication.reset();
    }
    // cache_finished_req releases its radix lock; a speculative trailing frame
    // retains its own buffer and stream dependencies, not the completed prefix.
    cache_.unpin_device(*running.pin);
    running.pin.reset();
    if (!running.final_publication && !requests_[request].kv_published) requests_[request].kv_published = cause_;
    if (!running.final_insertion) backup_prefix(runtime, *running.committed, request);
    respond(runtime, request);
}

void CacheProgram::publish_result(ProgramRuntime & runtime, std::size_t request) {
    auto & running = running_[request];
    if (running.publication_scheduled) return;
    const auto end = runtime.next_node();
    PlannedMutation mutation{ 0, { { 0, Boundary{}, action(ActionKind::FinalPublished, request) } }, {} };
    if (running.outputs_ready) mutation.dependencies.push_back({ *running.outputs_ready, end, graph::EdgeKind::DataDependency });
    if (running.final_insertion && running.final_insertion->completed)
        mutation.dependencies.push_back({ *running.final_insertion->completed, end, graph::EdgeKind::DataDependency });
    running.publication_scheduled = submit(runtime, std::move(mutation));
}

bool CacheProgram::complete() const {
    if (issue_) return true;
    const bool pending_insertion = std::ranges::any_of(running_, [](const RunningRequest & request) {
        return request.final_publication || (request.prefix_insertion && !request.prefix_insertion->completed)
               || (request.final_insertion && !request.final_insertion->completed);
    });
    if (pending_queries_ || pending_insertion || request_ != requests_.size() || !copies_.empty() || (storage_ && !storage_->idle())) return false;
    return std::ranges::all_of(running_, [](const RunningRequest & request) { return !request.compute; });
}

void CacheProgram::on_event(ProgramRuntime & runtime, const simulation::Event & event) {
    if (event.owner == Storage::owner) {
        const auto changed = storage_->on_event(runtime, event);
        const bool frontend_idle = std::ranges::none_of(running_, [](const RunningRequest & request) { return bool(request.compute); });
        if (frontend_idle
            && (request_ == requests_.size() || request_stage_ == RequestStage::BeforeStart || request_stage_ == RequestStage::ClientPacing
                || request_stage_ == RequestStage::Ingress))
            controller_turn();
        if (request_stage_ == RequestStage::PrefetchIssuing && storage_->results()[request_].issue_finished_ns) request_stage_ = RequestStage::Active;
        if (request_stage_ == RequestStage::PrefetchFinalizing && request_ < requests_.size()) {
            if (!storage_->results()[request_].ready) return;
            running_[request_].queried = false;
            request_stage_ = RequestStage::Active;
        }
        if (changed && waiting_) {
            cause_ = event.origin == simulation::EventOrigin::Completion ? std::optional(event.identity) : std::nullopt;
            advance(runtime);
        }
        return;
    }
    if (event.owner >= ComputeProgram::first_owner) {
        const auto request = event.owner - ComputeProgram::first_owner;
        auto & running = running_.at(request);
        running.compute->on_event(runtime, event);
        if (running.compute->issue()) {
            issue_ = running.compute->issue();
            return;
        }
        running.outputs_ready = running.compute->results_ready();
        if (!running.prefix_insertion && !requests_[request].prefill_prefix_published && running.compute->prefill_result_ready()) {
            cause_ = running.compute->prefill_result_ready();
            publish_prefill_prefix(runtime, request);
        }
        if (!requests_[request].response && running.compute->sent()) {
            cause_ = running.compute->sent();
            commit(runtime, request);
        }

        // The prefix now owns its committed pages. Return unused tail and
        // duplicate pages after the native free group and outstanding stream
        // writes, independently of a later discarded result on the caller.
        if (running.committed && running.outputs_ready && running.compute->grouped_release_complete()) {
            const auto pages = cache_.buffer_pages(*running.buffer);
            if (pages) {
                cache_.trim(*running.buffer, 0);
                requests_[request].released_device_pages += pages;
                requests_[request].pages_released = event.identity;
                if (waiting_) {
                    cause_ = event.identity;
                    advance(runtime);
                }
            }
        }
        if (running.final_publication && running.outputs_ready && (!running.final_insertion || running.final_insertion->completed)) {
            cause_ = running.compute->results_ready();
            publish_result(runtime, request);
        }
        if (running.compute->complete()) {
            cause_ = event.identity;
            finish_compute(runtime, request);
            if (waiting_) advance(runtime);
        }
        return;
    }
    cause_ = event.identity;
    if (event.action.kind == std::to_underlying(ActionKind::PrefixInserted)) { complete_insertion(runtime, event.action.subject, ResultControl::UpdatePrefix); }
    else if (event.action.kind == std::to_underlying(ActionKind::FinalInserted)) {
        complete_insertion(runtime, event.action.subject, ResultControl::CommitPrefix);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::FinalPublished)) {
        const auto request = event.action.subject;
        auto & running = running_[request];
        cache_.publish_all(*running.final_publication);
        cache_.acknowledge(*running.final_publication);
        running.final_publication.reset();
        requests_[request].kv_published = event.identity;
        if (running.final_insertion) {
            running.compute->resume_controls(runtime, event.identity);
            if (running.compute->issue()) issue_ = running.compute->issue();
        }
        else backup_prefix(runtime, *running.committed, request);
        if (waiting_) advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::ReleasedPages)) {
        auto & group = release_groups_[event.action.subject];
        group.completed = event.identity;
        auto & running = running_[group.request];
        std::size_t pages = 0;
        for (const auto & [point, count] : group.indices) pages += (count + page_tokens_ - 1) / page_tokens_;
        cache_.trim(*running.buffer, cache_.buffer_pages(*running.buffer) - pages);
        if (pages) {
            requests_[group.request].released_device_pages += pages;
            requests_[group.request].pages_released = event.identity;
        }
        finish_compute(runtime, group.request);
        if (waiting_) advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::PollGranted)) {
        const auto request = event.action.subject / backend_.participants;
        const auto rank = event.action.subject % backend_.participants;
        auto & running = running_[request];
        running.admission.push_back(event.identity);
        const Work work{ backend_.scheduler_idle, { { "participants", backend_.participants } } };
        PlannedMutation mutation{ 0,
                                  { { running.callers[rank], std::cref(work), action(ActionKind::PollReturned, request), true } },
                                  { { event.identity, runtime.next_node(), graph::EdgeKind::ResourceOrder } } };
        if (runtime.records_positions())
            mutation.operations.front().position = OperationPosition{ request, requests_[request].prefetch_poll_rounds - 1, std::nullopt, "scheduler_idle" };
        submit(runtime, std::move(mutation));
    }
    else if (event.action.kind == std::to_underlying(ActionKind::PollReturned)) {
        auto & running = running_[event.action.subject];
        running.poll_returns.push_back(event.identity);
        if (running.poll_returns.size() == backend_.participants) {
            // Zero NodeScale can otherwise create infinitely many idle turns
            // at one timestamp while an I/O completion waits in the future.
            if (runtime.now_ns() == running.poll_started_ns) throw std::runtime_error("A scheduler idle turn must advance simulation time");
            const auto end = runtime.next_node();
            PlannedMutation mutation{ 0, { { 0, Boundary{}, action(ActionKind::Admitted, event.action.subject) } }, {} };
            for (const auto returned : running.poll_returns) mutation.dependencies.push_back({ returned, end, graph::EdgeKind::Synchronization });
            submit(runtime, std::move(mutation));
        }
    }
    else if (event.action.kind == std::to_underlying(ActionKind::BroadcastDone)) {
        running_[event.action.subject].broadcast_done = true;
        request_stage_ = RequestStage::Active;
        advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::QueryDone)) { --pending_queries_; }
    else if (event.action.kind == std::to_underlying(ActionKind::QuerySubmitted)) {
        auto & running = running_[event.action.subject];
        running.query_submissions.push_back(event.identity);
        if (running.query_submissions.size() == backend_.participants) {
            const auto begin = runtime.next_node();
            PlannedMutation mutation{ 0, { { 0, Boundary{}, action(ActionKind::Admitted, event.action.subject) } }, {} };
            for (const auto submitted : running.query_submissions) mutation.dependencies.push_back({ submitted, begin, graph::EdgeKind::ResourceOrder });
            running.queried = true;
            runtime.submit(std::move(mutation));
        }
    }
    else if (event.action.kind == std::to_underlying(ActionKind::Received)) {
        request_stage_ = RequestStage::Waiting;
        advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::AdmissionGranted)) {
        auto & running = running_[event.action.subject];
        running.admission.push_back(event.identity);
        if (running.admission.size() == running.callers.size()) {
            const auto begin = runtime.next_node();
            PlannedMutation mutation{ 0, { { 0, Boundary{}, action(ActionKind::Admitted, event.action.subject) } }, {} };
            for (const auto grant : running.admission) mutation.dependencies.push_back({ grant, begin, graph::EdgeKind::ResourceOrder });
            runtime.submit(std::move(mutation));
        }
    }
    else if (event.action.kind == std::to_underlying(ActionKind::Admitted)) {
        controller_turn();
        auto & received = requests_[event.action.subject].received;
        if (!received) received = event.identity;
        request_stage_ = RequestStage::Active;
        advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::ResponseDone)) {

        // Capture the live allocator's high-water marks before background drain.
        auto & result = requests_[request_++];
        result.completed = true;
        result.peak_host_pages = cache_.peak_pages(Tier::Host);
        result.peak_device_pages = cache_.peak_pages(Tier::Device);

        // A reservation alone need not touch host memory. Backups finish as a
        // group. Physical file copies count even if a timeout rejects the page.
        result.host_written_rank_pages = backed_up_pages_ * backend_.participants + (storage_ ? storage_->stats().rank_copied_pages : 0);

        if (request_ == requests_.size() && std::ranges::none_of(running_, [](const RunningRequest & current) { return bool(current.compute); }))
            controller_turn();
        if (request_ < requests_.size()) {
            const auto pacing = runtime.next_node();
            PlannedMutation mutation{
                0,
                { { source_.client_resource(), SourceClientDelay{ request_, ClientInterval::BetweenRequests }, action(ActionKind::ClientReady, request_) } },
                { { event.identity, pacing, graph::EdgeKind::ClientOrder } }
            };
            if (!submit(runtime, std::move(mutation))) return;
            client_pacing_ = pacing;
            request_stage_ = RequestStage::ClientPacing;
        }
    }
    else if (event.action.kind == std::to_underlying(ActionKind::ClientReady)) {
        request_stage_ = RequestStage::BeforeStart;
        advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::CopyParticipantDone)) {
        copies_.at(event.action.subject).copy_completions.push_back(event.identity);
        join_copy(runtime, event.action.subject);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::LoadFailed)) {
        // Release only after the failed caller finishes, never while planning.
        cache_.unpin_host(*host_pin_);
        host_pin_.reset();
        request_stage_ = RequestStage::Active;
        advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::CopyGranted)) { submit_region_copy(runtime, event.action.subject, event.identity); }
    else if (event.action.kind == std::to_underlying(ActionKind::CopyReturned)) {
        const auto & turn = region_copy_turns_[event.action.subject];
        queues_.callers.release(runtime, running_[turn.request].callers[turn.rank], 0, event.identity);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::CopyDone)) {
        const auto transfer = event.action.subject;
        auto pending = std::move(copies_.at(transfer));

        // Publish the all-layer batch after every participant and retained caller
        // has completed; then acknowledge and release the source pins.
        cache_.publish_all(transfer);
        cache_.acknowledge(transfer);
        completed_copies_.push_back({ pending.kind, pending.pages, std::move(pending.caller_returns), std::move(pending.copy_completions), event.identity });
        if (pending.kind == CopyKind::Backup) {
            backed_up_pages_ += pending.pages;
            if (storage_) storage_->enqueue_write(runtime, pending.node, std::move(pending.storage_pages), event.identity);
        }
        else requests_[pending.request].loaded_pages += pending.pages;
        copies_.erase(transfer);
        if (pending.evict_after) return;
        if (waiting_) advance(runtime);
    }
    else if (event.action.kind == std::to_underlying(ActionKind::EvictionDone)) {
        // The explicit join preserves the whole backup batch in the DAG,
        // instead of depending only on whichever rank happened to finish last.
        for (const auto node : eviction_->nodes) {
            if (cache_.evict_device(node) == Eviction::Removed) ++device_evictions_;
        }
        eviction_->completed = true;
        advance(runtime);
    }
}

} // namespace markov::trace_graph::planning
