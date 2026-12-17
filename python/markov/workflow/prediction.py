"""Run one prepared prediction session, with base and costs isolated from evaluator data."""

from dataclasses import asdict
import fcntl
from pathlib import Path
import time

from markov.artifacts.request import PredictionRequest, read_json
from markov.artifacts.performance import encoded
from markov.artifacts.workload import Workload
from markov.artifacts.writing import write_json
from markov.instrumentation.modeling import ModelingProcess
from markov.workflow.capture import InferenceCapture
from markov.workflow.performance import select_models
from markov.workflow.preparation import PerformancePreparation
from markov.adapters.inference import capture_adapter, memory_adapter


def predict(request: PredictionRequest) -> dict:
    output = request.execution.output
    if request.base.manifest is not None and output.is_relative_to(request.base.manifest.parent):
        raise ValueError("Prediction output must be separate from the base capture")
    if request.models is not None and request.models.is_relative_to(output / "prediction"):
        raise ValueError("Prediction output must be separate from selected models")
    if request.database is not None and request.database.is_relative_to(output / "prediction"):
        raise ValueError("Prediction output must not expose the performance database")
    request.execution.output.mkdir(parents=True, exist_ok=True)
    with (request.execution.output / "prediction.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = request.execution.output / "workflow_state.json"
        try:
            result = _predict(request)
        except KeyboardInterrupt:
            write_json(state, {"phase": "stopped", "targets": len(request.targets)})
            raise
        except Exception as error:
            write_json(state, {"phase": "failed", "targets": len(request.targets), "issue": str(error)})
            raise

        write_json(
            state,
            {
                "phase": result["status"],
                "targets": len(request.targets),
                "completed_targets": sum(cell["status"] == "predicted" for cell in result.get("cells", [])),
                "cost_requirements": result.get("cost_requirements", []),
            },
        )
        return result


def _predict(request: PredictionRequest) -> dict:
    capture_adapter(request.deployment.framework).validate_prediction(request)
    begin = time.monotonic()
    state = request.execution.output / "workflow_state.json"
    write_json(state, {"phase": "selecting_costs", "targets": len(request.targets)})
    if request.execution.kernel_cache_initial_state is None:
        raise ValueError("Prediction requires execution.kernel_cache_initial_state: empty or prepared")
    output = request.execution.output / "prediction"
    process = ModelingProcess(output, request.execution.memory_limit_gib or 4)
    process.check_available()
    deployments = {target.deployment.tensor_parallel: target.deployment for target in request.targets}
    if request.models is not None and len(deployments) > 1:
        raise ValueError("Mixed target deployments require performance.database for independent model selection")
    allow_sampling = request.models is None and request.sampling_budget is not None
    models = {
        tp: select_models(
            deployment,
            request.models,
            request.database,
            request.execution.output / "performance" / f"tp{tp}",
            allow_sampling,
        )
        for tp, deployment in deployments.items()
    }
    performance_sec = time.monotonic() - begin
    workload = Workload.load(request.workload)
    capture_begin = time.monotonic()
    write_json(state, {"phase": "preparing_base", "targets": len(request.targets)})
    base = InferenceCapture(request, workload=workload).run(reuse=True)
    capture_sec = time.monotonic() - capture_begin
    if base["status"] not in ("completed", "reused"):
        return base

    manifest = Path(base["manifest"])
    output.mkdir(parents=True, exist_ok=True)
    prepared = request.execution.output / "prediction_input.json"
    inputs = {
        "manifest": str(manifest),
        "models": {str(tp): str(path) for tp, path in models.items()},
        "deployment": asdict(request.deployment),
        "workload": asdict(workload),
        "targets": [asdict(target) for target in request.targets],
        "kernel_cache_initial_state": request.execution.kernel_cache_initial_state,
        "node_scale": [asdict(rule) for rule in request.execution.node_scale],
        "record_graph": request.execution.record_graph,
        "bottlenecks": request.execution.bottlenecks,
    }
    seen = set()
    preparation = None
    while True:
        write_json(state, {"phase": "predicting", "targets": len(request.targets), "sampling_rounds": len(seen)})
        inputs["models"] = {str(tp): str(path) for tp, path in models.items()}
        write_json(prepared, inputs)
        result = process.run("predict", prepared, (manifest.parent, *models.values()))
        if result["status"] == "failed":
            return result
        requirements = {}
        for cell in result["cells"]:
            for gap in cell["cost_gaps"]:
                deployment = cell["deployment"]
                entry = requirements.setdefault(
                    encoded([deployment, gap]), {**gap, "deployment": deployment, "targets": []}
                )
                entry["targets"].append(cell["name"])
        result["cost_requirements"] = list(requirements.values())
        if not requirements or not allow_sampling:
            break
        missing = tuple(sorted(requirements))
        if missing in seen:
            result["preparation_issue"] = (
                "The same work requirements remain after shared preparation; no further capture was started"
            )
            break
        seen.add(missing)
        performance_begin = time.monotonic()
        if preparation is None:
            preparation = PerformancePreparation(request)
        write_json(
            state,
            {"phase": "preparing_costs", "targets": len(request.targets), "requirements": list(requirements.values())},
        )
        next_models = preparation.prepare(result, models)
        performance_sec += time.monotonic() - performance_begin
        if next_models is None:
            break
        models = next_models

    # Observe the executed target once, after any shared preparation has finished.
    memory_begin = time.monotonic()
    adapter = memory_adapter(request.deployment.framework)
    evidence = {tp: read_json(path).get("memory_evidence", []) for tp, path in models.items()}
    for cell in result["cells"]:
        if cell["status"] == "resource_infeasible":
            cell["memory"] = {"status": "unavailable", "issues": [cell["issue"]]}
        else:
            cell["memory"] = adapter.estimate_memory(cell, evidence[cell["deployment"]["tensor_parallel"]])

    result["memory_estimation_sec"] = time.monotonic() - memory_begin
    result["preparation"] = {
        "base_status": base["status"],
        "base_sec": capture_sec,
        "performance_source": "models" if request.models is not None else "database",
        "performance_sec": performance_sec,
        "sampling_rounds": preparation.rounds if preparation is not None else [],
        "sampling_state": str(preparation.task.state_path) if preparation is not None else None,
    }
    result["workflow_sec"] = time.monotonic() - begin
    write_json(process.report, result)
    result["report"] = str(process.report)
    return result
