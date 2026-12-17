#pragma once

#include "markov/adapters/replay.hpp"
#include "markov/trace_graph/graph/graph.hpp"
#include "markov/trace_graph/simulation/program_execution.hpp"

#include <nlohmann/json.hpp>

namespace markov::commands {

// The response is the original execution ID, before cancelled work is omitted.
void attach_trajectory(nlohmann::json & cell, const trace_graph::simulation::ProgramResult & result, trace_graph::graph::NodeId response);
nlohmann::json trajectory_replay_report(const adapters::PreparedReplay & input);

} // namespace markov::commands
