"""Organize production predictions and optional, separately registered measurements."""

import argparse
from dataclasses import asdict
from collections import defaultdict
import json
from pathlib import Path

from compare import compare_cell, effective_configuration, settings
from report import add_contrasts, by_target, summarize

from markov.artifacts.request import PredictionRequest, read_json, required_text
from markov.artifacts.workload import Workload
from markov.artifacts.writing import prediction_fields, selection_fields, write_json, write_rows


def identity(value):
    """Keep numerical equality and ignore object key order. Never key on display labels."""
    if isinstance(value, dict):
        return tuple(sorted((k, identity(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(identity(v) for v in value)
    return value


def description(deployment, config):
    if deployment["framework"] == "ktransformers":
        return (
            f"{config['kt_cpuinfer']} 线程 / {config['kt_threadpool_count']} 池 / "
            f"每层驻留 {config['kt_num_gpu_experts']} 个专家"
        )

    parts = [f"TP{deployment['tensor_parallel']}", f"KV {config['max_total_tokens']}", f"页 {config['page_size']}"]
    if not config.get("enable_hierarchical_cache"):
        return " · ".join([*parts, "仅设备"])

    write = {"write_back": "回写", "write_through": "写穿", "write_through_selective": "选择写"}
    policy = config["hicache_write_policy"]
    parts.extend([f"主机 {config['hicache_ratio']:g}×", write.get(policy, policy)])
    if config.get("hicache_storage_backend"):
        extra = config.get("hicache_storage_backend_extra_config", {})
        prefetch = config["hicache_storage_prefetch_policy"]
        mode = {"wait_complete": "等齐", "best_effort": "尽力", "timeout": "限时"}.get(prefetch, prefetch)
        if prefetch == "timeout" and "prefetch_timeout_max" in extra:
            mode += f" {extra['prefetch_timeout_max']:g} s"

        parts.append(f"文件{mode}")
        if "prefetch_threshold" in extra:
            parts.append(f"门槛 {extra['prefetch_threshold']}")
        if "max_size" in extra:
            parts.append(f"{extra['max_size'] / 2**30:g} GiB")

    if rates := config.get("hicache_transfer_bandwidth"):
        names = ("device_to_host", "host_to_device", "host_to_storage", "storage_to_host")
        parts.append("/".join(f"{rates[key] / 1e9:.3g}" for key in names) + " GB/s")
    return " · ".join(parts)


def table(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        write_rows(out, records)


class ScenarioPool:
    def __init__(self):
        self.scenarios = {}
        self.workloads = {}
        self.sources = {}
        self.inputs = {}
        self.pairs = []
        self.rows = []
        self.memory = []

    def register(self, entry, directory):
        path = (directory / entry["request"]).resolve()
        request = PredictionRequest.load(path)
        self.inputs[path] = request
        result = request.execution.output / "prediction/report.json"
        report = read_json(result)
        prepared = read_json(request.execution.output / "prediction_input.json")
        manifest = Path(report["manifest"])
        if manifest != Path(prepared["manifest"]) or request.base.manifest not in (None, manifest):
            raise ValueError(f"Request and result refer to different sources: {path}")

        # Compare the public input with the actual submission before assigning measurements.
        if (
            prepared["targets"] != [asdict(t) for t in request.targets]
            or prepared["deployment"] != asdict(request.deployment)
            or Workload.load(request.workload) != Workload.parse(prepared["workload"])
            or request.execution.kernel_cache_initial_state not in (None, prepared["kernel_cache_initial_state"])
        ):
            raise ValueError(f"Input changed after prediction: {path}")

        cells = report["cells"]
        targets = {t.name for t in request.targets}
        associations = entry.get("observations", {})
        if targets != {c["name"] for c in cells} or not associations.keys() <= targets:
            raise ValueError(f"Unmatched target names for {path}")

        choices = {}
        if entry.get("search_report"):
            search_path = (directory / entry["search_report"]).resolve()
            search = read_json(search_path)
            ordered = {row["name"]: row for row in search["candidates"]}
            if (
                Path(search["prediction_report"]) != result
                or ordered.keys() != targets
                or any(
                    ordered[c["name"]]["predicted_sec"] != c["formal_http_sec"]
                    or ordered[c["name"]].get("memory") != c.get("memory")
                    for c in cells
                )
            ):
                raise ValueError(f"Search and prediction outputs do not match: {search_path}")
            choices = selection_fields(search)
            for choice in choices.values():
                choice["report"] = str(search_path)

        prepared_state = prepared["kernel_cache_initial_state"]
        for cell in cells:
            if any(rule["factor"] != 1 and rule["matched_nodes"] for rule in cell.get("node_scale", [])):
                raise ValueError("Register the ordinary run. NodeScale is a diagnostic intervention.")

            name = cell["name"]
            observed = associations.get(name, {})

            # One estimate can be compared under different resource limits.
            # Each condition must have its own repeats and its own identity.
            cases = observed if isinstance(observed, list) else [observed]
            if not cases:
                raise ValueError(f"Empty measurement group: {name}")
            for case in cases:
                self.add(entry, directory, path, manifest, prepared_state, result, cell, case, choices.get(name))

    def add(self, entry, directory, path, manifest, boundary, result, cell, observed, choice):
        if path not in self.inputs:
            self.inputs[path] = PredictionRequest.load(path)
        if manifest not in self.sources:
            source = read_json(manifest.parent / "capture_input.json")
            workload = source["workload"]

            # Intern the actual ordered input once, including warmup and stopping conditions.
            key = json.dumps(workload, sort_keys=True, separators=(",", ":"))
            label = required_text(entry["workload"], "workload")
            count = len(workload["requests"]) - workload["formal_begin_index"]
            work = self.workloads.setdefault(key, (len(self.workloads), f"{label} {count} 请求"))
            self.sources[manifest] = (workload, work, source["deployment"], settings(effective_configuration(source)))

        workload, work, deployment, base = self.sources[manifest]
        origin = identity([deployment, base, entry["environment"]])
        name = cell["name"]
        environment = required_text(observed.get("environment", entry["environment"]), "environment")
        deployed = cell["deployment"]
        config = settings(cell["configuration"])
        role = "self" if deployed == deployment and config == base else "cross"
        model = Path(deployed["model"]).name
        changes = sorted(key for key in config.keys() | base.keys() if config.get(key) != base.get(key))
        if deployment["tensor_parallel"] != deployed["tensor_parallel"]:
            changes.insert(0, "tensor_parallel")
        target = identity([work[0], deployed, config, environment, boundary])
        label = " · ".join([model, work[1], description(deployed, config)])
        scenario = self.scenarios.setdefault(
            target,
            {
                "name": label,
                "model": model,
                "workload": work[1],
                "environment": environment,
                "deployment": deployed,
                "configuration": config,
                "initial": boundary,
                "predictions": {},
            },
        )

        # A catalogue is a selection, not a way to vote repeatedly for one run.
        # Compare alternative cost packs by building separate selections.
        if origin in scenario["predictions"]:
            other = scenario["predictions"][origin]
            if other["request"] == str(path) and other["target"] == name:
                return
            raise ValueError(f"Select one result for {label} from this base: {other['request']} and {path}")

        normal = [(directory / p).resolve() for p in observed.get("normal", [])]
        memory = (directory / observed["memory"]).resolve() if observed.get("memory") else None
        if observed and not normal:
            raise ValueError(f"Provide clean runs or omit the measurement for {name}")

        pair = compare_cell(cell, workload, normal, memory) if normal else {}
        timing = pair.get("timing", {})
        point = {
            "base": description(deployment, base),
            "source_environment": entry["environment"],
            "role": role,
            "changed_fields": ", ".join(changes),
            "target": name,
            "request": str(path),
            "manifest": str(manifest),
            "prediction_report": str(result),
            "selection": choice,
            "purpose": entry["purpose"],
            **prediction_fields(cell),
            "normal_observations": pair.get("normal", []),
            "observation": pair.get("observed"),
            "predicted_sec": cell["formal_http_sec"],
            "mean_sec": timing.get("mean_sec"),
            "ape_percent": timing.get("ape_percent"),
            "accuracy_percent": timing.get("accuracy_percent"),
            "measurement_issues": timing.get("issues", []),
            "n": timing.get("n", 0),
            "source_binding_checked": cell.get("resource_reservation", {}).get("native_cpu_binding_checked"),
            "samples_sec": timing.get("samples_sec", []),
            "workload_file": str(self.inputs[path].workload),
            "performance": str(self.inputs[path].database or self.inputs[path].models or ""),
        }
        scenario["predictions"][origin] = point
        self.rows.append(
            {
                "scenario": target,
                "line": model,
                "workload": work[1],
                "environment": environment,
                "initial": boundary,
                **point,
                "minimum_sec": timing.get("minimum_sec"),
                "maximum_sec": timing.get("maximum_sec"),
                "delta": timing.get("delta"),
                "signed_error_percent": timing.get("signed_error_percent"),
            }
        )
        if pair:
            pair.pop("requests")
            self.pairs.append((role, model, pair))
            if memory:
                point["memory_comparison"] = pair["memory"]
            for item in pair.get("memory", []):
                self.memory.append({"scenario": target, "request": str(path), "target": name, **item})

    def export(self, output):
        output.mkdir(exist_ok=True, parents=True)
        scenes = []
        names = defaultdict(list)
        for key, scene in self.scenarios.items():
            names[scene["name"]].append(key)

        for key, scene in self.scenarios.items():
            peers = names[scene["name"]]
            if len(peers) > 1:
                for field in ("initial", "environment", "configuration", "deployment"):
                    values = [self.scenarios[other][field] for other in peers]
                    if all(v == values[0] for v in values):
                        continue

                    value = scene[field]
                    if isinstance(value, dict):
                        fields = sorted(set().union(*values))
                        value = ", ".join(
                            f"{k}={value.get(k)}" for k in fields if any(v.get(k) != value.get(k) for v in values)
                        )
                    scene["name"] += " · " + value

            predictions = list(scene["predictions"].values())
            scenes.append({**scene, "predictions": predictions})

        if len({s["name"] for s in scenes}) != len(scenes):
            raise ValueError("Specify distinct workload descriptions for different input slices")
        add_contrasts(self.rows)
        write_json(output / "pool.json", scenes)
        for filename, rows in (
            ("predictions.csv", self.rows),
            ("targets.csv", by_target(self.rows)),
            ("memory.csv", self.memory),
        ):
            table(output / filename, ({**r, "scenario": self.scenarios[r["scenario"]]["name"]} for r in rows))

        table(output / "summary.csv", summarize(self.pairs))
        return {"scenarios": len(scenes), "predictions": len(self.rows), "paired": len(self.pairs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="JSON array of prediction requests and optional observations")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pool = ScenarioPool()
    for entry in json.loads(args.index.read_text(encoding="utf-8")):
        pool.register(entry, args.index.resolve().parent)
    print(json.dumps(pool.export(args.output)))
