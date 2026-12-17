"""Import independent facts and export selected offline responses; never collect or predict."""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations, groupby
import json
import math
from pathlib import Path
from statistics import median

from markov.artifacts.performance import PerformanceData, encoded, maintenance_document
from markov.artifacts.request import Deployment, read_json, reject_unknown, required_text
from markov.artifacts.writing import write_json
from markov.adapters.inference import memory_adapter
from markov.adapters.sglang import (
    cache_control_measurements,
    cache_measurements,
    file_measurements,
    prefetch_measurements,
    region_measurements,
    scheduler_measurements,
)
from markov.adapters.ascend import tensor_device_measurements, tensor_measurements, tensor_queue_measurements
from markov.adapters.ktransformers import measurements as kt_measurements


ADAPTERS = {
    "ktransformers_regions": kt_measurements,
    "sglang_cache_io": cache_measurements,
    "sglang_cache_controls": cache_control_measurements,
    "sglang_file_workers": file_measurements,
    "sglang_prefetch_query": prefetch_measurements,
    "sglang_regions": region_measurements,
    "sglang_scheduler": scheduler_measurements,
    "ascend_tensor": tensor_measurements,
    "ascend_tensor_device": tensor_device_measurements,
    "ascend_tensor_queue": tensor_queue_measurements,
}


Points = list[tuple[dict[str, float], float]]


def select_models(
    deployment: Deployment, models: Path | None, database: Path | None, output: Path, allow_create: bool = False
) -> Path:
    """Export the maintained selection; prediction neither fits nor opens SQLite."""
    if models is not None:
        models.stat()
        return models
    if database is None:
        raise ValueError("Prediction needs performance.models or a maintained performance.database")
    if allow_create:
        database.parent.mkdir(parents=True, exist_ok=True)
    else:
        database.stat()
    store = PerformanceData(database, readonly=database.exists())
    try:
        selected = store.selected_models(asdict(deployment))
    finally:
        store.close()
    if selected is None:
        selected = {"deployment": asdict(deployment), "models": []}

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "selected_models.json"
    if destination == database:
        raise ValueError("Selected model output would replace the performance database")
    write_json(destination, selected)
    return destination


def least_squares(columns: list[list[float]], target: list[float]) -> list[float] | None:
    """Scaled QR; a dependent feature set has no unique least-squares response."""
    count = len(columns)
    q, scales = [], []
    upper = [[0.0] * count for _ in columns]
    for index, column in enumerate(columns):
        scale = math.sqrt(sum(value * value for value in column))
        if scale == 0:
            return None
        scales.append(scale)
        values = [value / scale for value in column]
        for before, basis in enumerate(q):
            upper[before][index] = sum(a * b for a, b in zip(basis, values))
            values = [value - upper[before][index] * axis for value, axis in zip(values, basis)]
        upper[index][index] = math.sqrt(sum(value * value for value in values))
        if upper[index][index] <= math.ulp(1.0) * len(target):
            return None
        q.append([value / upper[index][index] for value in values])

    projected = [sum(axis * value for axis, value in zip(basis, target)) for basis in q]
    fitted = [0.0] * count
    for index in reversed(range(count)):
        fitted[index] = (
            projected[index] - sum(upper[index][after] * fitted[after] for after in range(index + 1, count))
        ) / upper[index][index]
    return [value / scale for value, scale in zip(fitted, scales)]


def affine(points: Points, feature: str | list[str] | None) -> dict:
    if feature is None:
        return {"intercept_ns": median(duration for _, duration in points), "coefficients_ns": {}}

    names = feature if isinstance(feature, list) else [feature]
    columns = [[work[name] for work, _ in points] for name in names]
    target = [duration for _, duration in points]
    centers = [sum(column) / len(column) for column in columns]
    center_y = sum(target) / len(target)
    centered = [[value - center for value in column] for column, center in zip(columns, centers)]
    coefficients = least_squares(centered, [value - center_y for value in target])
    if coefficients is None:
        raise ValueError(f"Measured feature columns are constant or linearly dependent: {names}")
    intercept = center_y - sum(value * center for value, center in zip(coefficients, centers))
    if not all(math.isfinite(value) for value in (intercept, *coefficients)):
        raise ValueError("Training produced a nonfinite response")
    if any(
        intercept + sum(value * features[name] for name, value in zip(names, coefficients)) < 0
        for features, _ in points
    ):
        raise ValueError("Training produced a negative duration at a measured work point")
    return {"intercept_ns": intercept, "coefficients_ns": dict(zip(names, coefficients))}


def nonnegative_affine(points: Points, features: str | list[str] | None) -> dict:
    """Enumerate active sets for the few nonnegative additive service terms."""
    if features is None:
        return affine(points, None)

    names = features if isinstance(features, list) else [features]
    columns = [[1.0] * len(points)] + [[work[name] for work, _ in points] for name in names]
    target = [duration for _, duration in points]
    mean = sum(target) / len(target)
    best_error, best = sum((value - mean) ** 2 for value in target), {0: mean}
    for count in range(1, len(columns) + 1):
        for active in combinations(range(len(columns)), count):
            fitted = least_squares([columns[index] for index in active], target)
            if fitted is None or any(value < 0 for value in fitted):
                continue
            error = sum(
                (duration - sum(value * columns[column][row] for value, column in zip(fitted, active))) ** 2
                for row, duration in enumerate(target)
            )
            if error < best_error:
                best_error = error
                best = dict(zip(active, fitted))
    return {
        "intercept_ns": best.get(0, 0.0),
        "coefficients_ns": {name: best.get(index + 1, 0.0) for index, name in enumerate(names)},
    }


def evaluate_response(response: dict, features: dict[str, float]) -> float:
    value = response["intercept_ns"] + sum(
        coefficient * features[name] for name, coefficient in response["coefficients_ns"].items()
    )
    if "hinge" in response:
        term = response["hinge"]
        value += term["coefficient_ns"] * max(0.0, features[term["feature"]] - term["knot"])
    return value


def _hinged_response(points: Points, features: list[str], coordinate: str) -> dict:
    """Fit one continuous knee, using measured-coordinate partitions only."""
    response = nonnegative_affine(points, features)
    best_error = sum((duration - evaluate_response(response, work)) ** 2 for work, duration in points)
    coordinates = sorted({work[coordinate] for work, _ in points})
    others = [name for name in features if name != coordinate]

    for lower, upper in zip(coordinates, coordinates[1:]):
        transformed = [
            (
                {
                    **work,
                    "_hinge_span": work[coordinate] - lower if work[coordinate] > lower else 0.0,
                    "_hinge_shift": -1.0 if work[coordinate] > lower else 0.0,
                },
                duration,
            )
            for work, duration in points
        ]
        fitted = nonnegative_affine(transformed, [*others, "_hinge_span", "_hinge_shift"])
        slope = fitted["coefficients_ns"]["_hinge_span"]
        if slope == 0:
            continue

        # The negative active offset yields the knee; it is not a work feature.
        knot = lower + fitted["coefficients_ns"]["_hinge_shift"] / slope
        if not lower <= knot <= upper:
            continue
        candidate = {
            "intercept_ns": fitted["intercept_ns"],
            "coefficients_ns": {name: fitted["coefficients_ns"][name] for name in others},
            "hinge": {"feature": coordinate, "knot": knot, "coefficient_ns": slope},
        }
        error = sum((duration - evaluate_response(candidate, work)) ** 2 for work, duration in points)
        if error < best_error:
            best_error, response = error, candidate
    return response


def _fit_response(points: Points, recipe: dict) -> dict:
    feature = recipe["feature"]
    initialization = recipe.get("initialization_features", [])
    selected = [(work, duration) for work, duration in points if not any(work[name] for name in initialization)]
    names = feature if isinstance(feature, list) else [feature]
    names = [name for name in names if name is not None and name not in initialization]
    if not selected:
        raise ValueError("Separating initialization requires independent steady measurements")
    fit = nonnegative_affine if recipe.get("nonnegative", False) else affine
    if "hinge" in recipe:
        response = _hinged_response(selected, names, recipe["hinge"])
    else:
        response = fit(selected, names if feature is not None else None)

    # First phase and later new specializations are disjoint observations.
    # Estimate their additional cost after steady work, without tilting its slope.
    for name in initialization:
        cold = [(work, duration) for work, duration in points if work[name]]
        if cold:
            numerator = sum(work[name] * (duration - evaluate_response(response, work)) for work, duration in cold)
            denominator = sum(work[name] ** 2 for work, _ in cold)
            response["coefficients_ns"][name] = max(0.0, numerator / denominator)
    return response


def required_variables(recipe: dict) -> set[str]:
    feature = recipe["feature"]
    predictors = set(feature if isinstance(feature, list) else [feature]) - {None}
    return predictors.union(recipe.get("coverage_features", []))


def train_response(kind: tuple[str, str, str], recipe: dict, samples: Points, sources: list[str]) -> dict:
    points = []
    for features, rows in groupby(sorted(samples, key=lambda row: encoded(row[0])), key=lambda row: encoded(row[0])):
        points.append((json.loads(features), median(duration for _, duration in rows)))
    if not points:
        raise ValueError(f"No non-warmup samples for {kind[0]}")
    names = set(points[0][0])
    variables = required_variables(recipe)
    if not variables <= names or any(set(features) != names for features, _ in points):
        raise ValueError(f"Missing or inconsistent variables for {kind[0]}. Reimport captures into a fresh database.")
    curve = recipe.get("curve")
    for name in names - variables - {curve}:
        if len({features[name] for features, _ in points}) != 1:
            raise ValueError(f"Response needs a different model form for varying {name}: {kind[0]}")

    if curve is None:
        response = _fit_response(points, recipe)
        response = {"form": "hinge" if "hinge" in response else "affine", **response}
    else:
        response = {"form": "coefficient_curve", "feature": curve, "points": []}
        for coordinate in sorted({features[curve] for features, _ in points}):
            selected = [(features, duration) for features, duration in points if features[curve] == coordinate]
            response["points"].append({"coordinate": coordinate, **_fit_response(selected, recipe)})
    return {
        "operation": kind[0],
        "implementation": kind[1],
        "timing_scope": kind[2],
        "ranges": {name: [min(p[name] for p, _ in points), max(p[name] for p, _ in points)] for name in sorted(names)},
        "measured_points": [features for features, _ in points],
        "allow_new_combinations": True,
        "extrapolation_features": recipe.get("extrapolation_features", []),
        "sources": sources,
        "limitations": recipe["limitations"],
        "response": response,
    }


def _import_capture(store: PerformanceData, item: dict, deployment: dict) -> dict:
    adapter = ADAPTERS[item["adapter"]]
    source = Path(item["capture"])
    metadata = adapter.metadata(source)
    context = adapter.context(metadata, deployment)

    # Several timing adapters consume the same region artifact. Only its
    # capture input records whether external memory polling affected it.
    if metadata.get("kind") in ("independent_kt_measurements", "independent_region_measurements"):
        capture = read_json(source.parent / "capture_input.json")
        if not capture.get("calibration") or capture.get("semantic") or capture.get("profiling"):
            raise ValueError(f"Region import requires an independent calibration: {source}")

        if capture.get("observe_memory"):
            from markov.adapters.ascend.memory_calibration import memory_facts

            if adapter not in (kt_measurements, region_measurements):
                raise ValueError(f"Import memory observations through the framework's region adapter: {source}")
            layout = memory_adapter(deployment["framework"]).memory_layout
            metadata["memory"] = memory_facts(source.parent, layout)
            return store.import_capture(source, item["adapter"], context, metadata, ())

    return store.import_capture(source, item["adapter"], context, metadata, adapter.measurements(source, metadata))


def maintain_performance(path: Path, *, extend_coverage: bool = False) -> dict:
    raw = maintenance_document(path)
    database = Path(raw["database"])
    deployment = raw["deployment"]
    training = [Path(item) for item in raw["training"]]
    responses = None
    if "responses" in raw:
        if not isinstance(raw["responses"], list) or not raw["responses"]:
            raise ValueError("responses must be a nonempty list of cost kinds")
        responses = set()
        for item in raw["responses"]:
            reject_unknown(item, {"operation", "implementation", "timing_scope"}, "cost response")
            responses.add(
                tuple(required_text(item[key], key) for key in ("operation", "implementation", "timing_scope"))
            )

    if not training and ("output" in raw or "models" in raw):
        raise ValueError("Model export requires an explicit training capture selection")
    if not training and not raw.get("imports"):
        raise ValueError("Performance maintenance needs imports or an explicit training selection")
    output = Path(raw["output"]) if training else None
    imports = [Path(item["capture"]) for item in raw["imports"]]
    if output is not None and (
        output in (database, path.resolve())
        or any(output.is_relative_to(source.parent) for source in training + imports)
    ):
        raise ValueError("Model output must be separate from the database, request and captured source directories")
    database.parent.mkdir(parents=True, exist_ok=True)
    store = PerformanceData(database)
    try:
        selected = (
            read_json(Path(raw["models"]))
            if "models" in raw
            else store.selected_models(deployment) or {"deployment": deployment, "models": []}
        )
        if selected["deployment"] != deployment:
            raise ValueError("Selected models belong to a different deployment")

        imported = [_import_capture(store, item, deployment) for item in raw["imports"]]
        memory = store.memory_evidence(deployment)

        grouped, recipes, sources = {}, {}, {}
        conditions = {}
        sample_count = 0
        identities = set()
        for source in training:
            capture, samples = store.samples(source)
            if capture.identity in identities:
                raise ValueError("A physical training capture can only be selected once")
            identities.add(capture.identity)
            adapter_name, current, metadata = capture.adapter, capture.context, capture.metadata
            if "memory" in metadata:
                raise ValueError(
                    f"Memory observation affects timing. Select a clean calibration for training: {source}"
                )
            if current != ADAPTERS[adapter_name].context(metadata, deployment):
                raise ValueError(f"Training capture belongs to different measurement conditions: {source}")
            recipes.update(
                (kind, recipe)
                for kind, recipe in ADAPTERS[adapter_name].recipes(metadata).items()
                if responses is None or kind in responses or extend_coverage
            )
            for operation, implementation, scope, features, duration in samples:
                kind = (operation, implementation, scope)
                if responses is not None and kind not in responses and not extend_coverage:
                    continue

                if kind in conditions and conditions[kind] != current:
                    raise ValueError(f"Training selection mixes measurement conditions for {operation}/{scope}")
                conditions[kind] = current
                grouped.setdefault(kind, []).append((features, duration))
                sources.setdefault(kind, set()).add(capture.identity)
                sample_count += 1
        if responses is not None and extend_coverage:
            # One capture can extend several related responses, not only the
            # first missing operation that stopped the previous simulation.
            for model in selected["models"]:
                kind = tuple(model[key] for key in ("operation", "implementation", "timing_scope"))
                if any(
                    name not in model["ranges"] or not model["ranges"][name][0] <= value <= model["ranges"][name][1]
                    for features, _ in grouped.get(kind, [])
                    for name, value in features.items()
                ):
                    responses.add(kind)
            recipes = {kind: recipe for kind, recipe in recipes.items() if kind in responses}
            sample_count = sum(len(grouped.get(kind, [])) for kind in recipes)
        trained = [
            train_response(kind, recipe, grouped.get(kind, []), sorted(sources.get(kind, set())))
            for kind, recipe in recipes.items()
        ]
        # Publish only successfully trained responses. SQLite keeps the current
        # selection; the small export is the predictor's isolated input.
        by_kind = {}
        for model in selected["models"]:
            kind = tuple(model[key] for key in ("operation", "implementation", "timing_scope"))
            if kind in by_kind:
                raise ValueError(f"Duplicate selected response: {kind}")
            by_kind[kind] = model
        for model in trained:
            by_kind[tuple(model[key] for key in ("operation", "implementation", "timing_scope"))] = model
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(output, {"deployment": deployment, "models": list(by_kind.values()), "memory_evidence": memory})
            store.publish_models(deployment, list(by_kind.values()))
    finally:
        store.close()
    return {
        "status": "completed",
        "database": str(database),
        "imports": imported,
        "training_captures": len(training),
        "training_samples": sample_count,
        "trained_models": len(trained),
        "trained_responses": [
            {key: model[key] for key in ("operation", "implementation", "timing_scope")} for model in trained
        ],
        "selected_models": len(by_kind),
        "memory_observations": [{key: sample.get(key) for key in ("status", "source", "issues")} for sample in memory],
        "models": str(output) if output else None,
        "qualification": "Offline fit from explicitly selected independent captures; not held-out or E2E accuracy evidence",
    }
