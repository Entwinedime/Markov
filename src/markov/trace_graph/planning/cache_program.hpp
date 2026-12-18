#pragma once

#include "markov/trace_graph/planning/bandwidth.hpp"

#include "markov/trace_graph/planning/cache.hpp"
#include "markov/trace_graph/planning/compute_program.hpp"
#include "markov/trace_graph/planning/program.hpp"
#include "markov/trace_graph/planning/region_compute.hpp"
#include "markov/trace_graph/planning/storage.hpp"
#include "markov/trace_graph/source/context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace markov::trace_graph::planning {

struct CacheBackend {
    std::size_t layers, bytes_per_token, participants, minimum_load_tokens;

    // Native allocation may reclaim headroom beyond the slots it consumes.
    std::size_t prefill_allocation_extra_pages;
    WorkKind load, backup, backup_caller, backup_completion, load_prepare, load_caller, load_completion, load_failure;

    // Targets share one immutable native recipe, not mutable cache state.
    std::shared_ptr<const CallSequence> backup_calls;
    StorageBackend storage;
    WorkKind scheduler_idle;
};

struct CacheRequestResult {
    std::size_t device_hit_pages = 0, loaded_pages = 0, prefill_tokens = 0;
    std::size_t peak_host_pages = 0, peak_device_pages = 0, host_written_rank_pages = 0;
    bool new_preparation = false;
    std::size_t deferred_kv_pages = 0;
    std::size_t released_device_pages = 0;
    std::size_t query_index_copies = 0, query_operations = 0;
    std::size_t failed_load_attempts = 0;
    std::size_t prefetch_poll_rounds = 0;
    std::optional<std::size_t> device_pages_allocated_since_return;
    bool completed = false;
    std::optional<graph::NodeId> start, arrived, received, prefill_prefix_published, response, kv_published, pages_released, work_completed;
};

struct CacheCopyResult {
    CopyKind kind;
    std::size_t pages;
    std::vector<graph::NodeId> caller_returns, completion_observations;
    graph::NodeId published;
};

// Pressure at the failed allocation, before outstanding file workers drain.
struct CacheShortfall {
    std::size_t request, required, available, free_host;
    std::size_t pending_writes, undrained_write_count, reserved_reads;
};

// Cache/storage, known compute and interpreted native controls share one clock.
// Component completion does not qualify the full request or all cross-stream dependencies.
class CacheProgram final : public Program, public RequestControls {
public:
    CacheProgram(const source::SourceContext & source, std::size_t page_tokens, CacheConfig config, CacheBackend backend,
                 std::optional<StorageConfig> storage = std::nullopt, std::optional<KernelCacheInitial> kernel_cache_initial = std::nullopt,
                 std::optional<RegionBackend> regions = std::nullopt, std::optional<BandwidthLimits> bandwidth = std::nullopt);

    // Storage borrows this cache, so the program must remain at one address.
    CacheProgram(const CacheProgram &) = delete;
    void start(ProgramRuntime & runtime) override;
    void on_event(ProgramRuntime & runtime, const simulation::Event & event) override;
    bool complete() const override;

    std::size_t resources() const {
        return compute_resource_begin() + (regions_ ? 2 * backend_.participants : source_.observations().collective_groups.size())
               + (bandwidth_ ? bandwidth_->resources() : 0);
    }
    ComputeStats compute_stats() const;
    const Storage * storage() const { return storage_ ? &*storage_ : nullptr; }
    const std::vector<CacheRequestResult> & requests() const { return requests_; }
    const std::vector<CacheCopyResult> & completed_copies() const { return completed_copies_; }
    const std::optional<std::string> & issue() const { return issue_; }
    const std::optional<CacheShortfall> & shortfall() const { return shortfall_; }
    const PreparationCache & preparations() const { return preparations_; }
    std::size_t backups() const { return backups_; }
    std::size_t loads() const { return loads_; }
    std::size_t device_evictions() const { return device_evictions_; }
    std::size_t host_evicted_pages() const { return host_evicted_pages_ + (storage_ ? storage_->stats().host_evicted_pages : 0); }
    std::size_t peak_device_pages() const { return cache_.peak_pages(Tier::Device); }
    std::size_t peak_host_pages() const { return cache_.peak_pages(Tier::Host); }

private:
    enum class ActionKind : std::uint32_t {
        CopyDone,
        CopyParticipantDone,
        CopyGranted,
        CopyReturned,
        EvictionDone,
        Received,
        AdmissionGranted,
        Admitted,
        ResponseDone,
        PrefixInserted,
        FinalInserted,
        FinalPublished,
        ReleasedPages,
        QuerySubmitted,
        QueryDone,
        ClientReady,
        PollGranted,
        PollReturned,
        LoadFailed,
        BroadcastDone
    };
    enum class RequestStage {
        BeforeStart,
        ClientPacing,
        Ingress,
        Waiting,
        Admitting,
        Active,
        Querying,
        Broadcasting,
        PrefetchIssuing,
        PrefetchPolling,
        PrefetchFinalizing,
        LoadFailure,
        Response
    };
    enum class RoomStatus { Ready, Waiting, Unavailable };
    static simulation::Action action(ActionKind kind, std::size_t subject) { return { std::to_underlying(kind), subject }; }

    struct PendingCopy {
        RadixId node;
        bool evict_after;
        CopyKind kind;
        std::size_t pages, request;
        std::optional<graph::NodeId> completion;
        std::vector<PrefixId> storage_pages;
        std::vector<graph::NodeId> copy_completions = {}, caller_returns = {};
    };
    struct RegionCopyTurn {
        TransferId transfer;
        std::size_t request, rank;
    };
    struct EvictionBatch {
        std::size_t requested_pages;
        std::vector<RadixId> nodes;
        bool completed = false;
    };
    struct RunningRequest {
        struct Insertion {
            RadixId leaf;
            std::size_t duplicate_pages;
            std::vector<Work> work;
            std::vector<graph::NodeId> completions;
            std::optional<graph::NodeId> completed;
        };
        std::unique_ptr<RequestComputation> compute;
        std::optional<BufferId> buffer;
        std::optional<RadixId> pin, committed;
        std::optional<PublicationId> prefix_publication, final_publication;
        std::vector<std::size_t> callers;
        std::vector<graph::NodeId> admission;
        std::vector<graph::NodeId> query_submissions;
        std::vector<graph::NodeId> poll_returns;
        graph::Time poll_started_ns = 0;
        std::map<std::size_t, std::size_t> admission_gaps;
        bool queried = false, load_failed = false, broadcast_done = false, frontend_control_complete = false;
        std::optional<Insertion> prefix_insertion, final_insertion;
        std::optional<std::vector<Work>> prefix_match;
        std::map<ResultControl, std::vector<TransferId>> backups;
        std::map<std::pair<std::size_t, ResultControl>, std::size_t> release_groups;
        std::map<std::size_t, std::size_t> allocation_views;
        std::optional<graph::NodeId> outputs_ready;
        bool publication_scheduled = false;
    };

    struct ReleaseGroup {
        std::size_t request;
        std::map<ResultControl, std::size_t> indices;
        std::optional<std::size_t> free_pages;
        std::vector<graph::NodeId> completions;
        std::optional<graph::NodeId> completed;
    };
    std::size_t release_group(std::size_t request, std::size_t frame, ResultControl group);
    void controller_turn() override {
        if (storage_) storage_->drain_controls();
    }
    FrameInput begin_frame(std::size_t request, std::size_t frame, FrameInput input) override;
    std::optional<ControlWork> begin_result_control(std::size_t request, std::size_t frame, ResultControlPoint control) override;
    std::vector<Work> result_control_work(std::size_t request, std::size_t frame, ResultControlPoint control);
    void join_copy(ProgramRuntime & runtime, TransferId transfer);
    void end_result_control(ProgramRuntime & runtime, std::size_t request, std::size_t frame, ResultControlPoint control, graph::NodeId completion) override;
    void finish_compute(ProgramRuntime & runtime, std::size_t request);
    void complete_insertion(ProgramRuntime & runtime, std::size_t request, ResultControl control);
    void advance(ProgramRuntime & runtime);
    void begin_request(ProgramRuntime & runtime, bool drain);
    void wait_for_progress(ProgramRuntime & runtime);
    void poll_prefetch(ProgramRuntime & runtime);
    void respond(ProgramRuntime & runtime, std::size_t request);
    void compute(ProgramRuntime & runtime, const PendingCopy * load = nullptr);
    void admit(ProgramRuntime & runtime, RadixId prefix, const PendingCopy * load = nullptr);
    void query(ProgramRuntime & runtime, std::span<const PrefixId> lookup, const CacheMatch & matched);
    void publish_prefill_prefix(ProgramRuntime & runtime, std::size_t request);
    void backup_prefix(ProgramRuntime & runtime, RadixId leaf, std::size_t request);
    void commit(ProgramRuntime & runtime, std::size_t request);
    void publish_result(ProgramRuntime & runtime, std::size_t request);
    RoomStatus make_device_room(ProgramRuntime & runtime, std::size_t pages);
    void decline_load(ProgramRuntime & runtime, const CacheMatch & matched);
    bool make_host_room(std::size_t pages);
    bool copy(ProgramRuntime & runtime, TransferId transfer, RadixId node, CopyKind kind, std::size_t pages, bool evict_after, std::size_t request);
    bool eviction_backup(ProgramRuntime & runtime, TransferId transfer, RadixId node, std::size_t pages, std::size_t request);
    bool region_copy(ProgramRuntime & runtime, TransferId transfer, RadixId node, CopyKind kind, std::size_t pages, bool evict_after, std::size_t request);
    bool submit_region_copy(ProgramRuntime & runtime, std::size_t turn, graph::NodeId cause);
    bool submit(ProgramRuntime & runtime, PlannedMutation mutation);
    std::size_t base_resource_count() const {
        return source_.observations().resources.size() + (regions_ && !regions_->transfer_source_control ? backend_.participants : 0);
    }
    std::size_t compute_resource_begin(bool storage) const { return base_resource_count() + (storage ? 4 : 2) * backend_.participants + storage; }
    std::size_t compute_resource_begin() const { return compute_resource_begin(storage_.has_value()); }

    const source::SourceContext & source_;
    const std::size_t page_tokens_;
    Cache cache_;
    const CacheBackend backend_;
    PreparationCache preparations_;
    std::optional<RegionBackend> regions_;
    RegionPreparation region_preparation_;
    std::optional<Bandwidth> bandwidth_;
    std::optional<Storage> storage_;
    ExecutionQueues queues_;
    std::vector<RunningRequest> running_;
    std::vector<ReleaseGroup> release_groups_;
    ComputeStats compute_stats_;
    std::vector<CacheRequestResult> requests_;
    std::map<TransferId, PendingCopy> copies_;
    std::vector<RegionCopyTurn> region_copy_turns_;
    std::vector<CacheCopyResult> completed_copies_;
    std::array<std::optional<graph::NodeId>, 2> copy_frontier_;
    std::optional<EvictionBatch> eviction_;
    std::optional<RadixId> host_pin_;
    std::optional<std::string> issue_;
    std::optional<CacheShortfall> shortfall_;
    std::optional<graph::NodeId> cause_;
    std::optional<graph::NodeId> client_pacing_;
    std::size_t request_ = 0;
    std::size_t backups_ = 0, loads_ = 0, device_evictions_ = 0, host_evicted_pages_ = 0;
    std::size_t backed_up_pages_ = 0;
    std::size_t pending_queries_ = 0;
    RequestStage request_stage_ = RequestStage::BeforeStart;
    bool waiting_ = false;
};

} // namespace markov::trace_graph::planning
