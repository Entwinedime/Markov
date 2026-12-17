#pragma once

#include "markov/trace_graph/graph/graph.hpp"
#include "markov/trace_graph/planning/work.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

namespace markov::trace_graph::cost {

struct Range {
    double lower;
    double upper;
};

// Outside coordinates grouped by the independent response that supplied time.
using Extrapolation = std::map<std::size_t, std::map<std::string, Range>>;

struct HingeTerm {
    std::string feature;
    double knot;
    double coefficient_ns;
};

struct AdditiveResponse {
    double intercept_ns;
    planning::Features coefficients_ns;
    std::optional<HingeTerm> hinge = {};
};

struct CoefficientPoint {
    double coordinate;
    AdditiveResponse response;
};

struct CoefficientCurve {
    std::string feature;
    std::vector<CoefficientPoint> points;
};

using Formula = std::variant<AdditiveResponse, CoefficientCurve>;

struct Model {
    planning::WorkKind kind;
    Formula response;
    std::map<std::string, Range> ranges;
    std::set<std::vector<double>> measured_points;
    std::set<std::string> extrapolation_features;
    bool allow_new_combinations;
    std::vector<std::string> sources;
    std::vector<std::string> limitations = {};
};

enum class Status {
    Ready,
    MissingModel,
    MissingFeatures,
    OutsideDomain,
    UnmeasuredCombination,
    InvalidResponse,
    UnobservedSource,
    UnresolvedSourceWait,
    UnmodeledSourceWork
};
enum class Coverage {
    Measured,
    NewCombination,
    Extrapolated,
    SourceService,
    SourceObservedResponse,
    SourceResidual,
    SourceRegionResidual,
    SourceCpuResidual,
    SourceCpuEstimate,
    SourceDispatchResidual,
    SourceControlEstimate
};

struct Response {
    Status status;
    std::optional<graph::Time> duration_ns;
    std::optional<Coverage> coverage;
    std::vector<std::string> affected_features;
    std::optional<std::size_t> model;
};

// Immutable, indexed once per prediction session. No database, fitting, target
// identities or structural decisions are reachable through this interface.
class Models {
public:
    explicit Models(std::vector<Model> models);
    Response query(const planning::Work & work) const;
    const Model & model(std::size_t index) const { return models_[index]; }
    std::size_t size() const { return models_.size(); }

private:
    std::vector<Model> models_;
    std::map<planning::WorkKind, std::size_t> index_;
};

} // namespace markov::trace_graph::cost
