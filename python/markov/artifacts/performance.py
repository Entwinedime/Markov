"""Store independent measurements by capture, original position and quantity."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3

from markov.artifacts.request import Deployment, read_json, reject_unknown, resolve_path


def maintenance_document(path: Path) -> dict:
    raw = read_json(path)
    reject_unknown(
        raw,
        {"database", "deployment", "imports", "training", "models", "output", "responses"},
        "performance maintenance",
    )
    raw["deployment"] = asdict(Deployment.parse(raw["deployment"]))
    directory = path.resolve().parent
    for key in ("database", "models", "output"):
        if key in raw:
            raw[key] = str(resolve_path(directory, raw[key]))
    raw["training"] = [str(resolve_path(directory, value)) for value in raw.get("training", [])]
    imports = []
    for item in raw.get("imports", []):
        reject_unknown(item, {"adapter", "capture"}, "measurement import")
        imports.append({**item, "capture": str(resolve_path(directory, item["capture"]))})
    raw["imports"] = imports
    return raw


@dataclass(frozen=True)
class Measurement:
    position: int
    quantity: str
    operation: str
    implementation: str
    timing_scope: str
    features: dict[str, float]
    duration_ns: int
    warmup: bool


@dataclass(frozen=True)
class CaptureRecord:
    identity: str
    adapter: str
    context: dict
    metadata: dict


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class PerformanceData:
    def __init__(self, path: Path, readonly: bool = False):
        if readonly and not path.is_file():
            raise ValueError(
                f"Performance database not found: {path}. Import independent measurements with maintain "
                "or set performance.sampling_budget and execution.capture to prepare missing costs."
            )
        self.connection = (
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
        )
        self.connection.execute("PRAGMA foreign_keys = ON")
        if readonly:
            return

        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS captures (
                identity TEXT PRIMARY KEY,
                adapter TEXT NOT NULL,
                context TEXT NOT NULL,
                metadata TEXT NOT NULL,
                origin TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS capture_origins ON captures(origin);
            CREATE TABLE IF NOT EXISTS capture_locations (
                path TEXT PRIMARY KEY,
                capture TEXT NOT NULL REFERENCES captures(identity)
            );
            CREATE TABLE IF NOT EXISTS measurements (
                capture TEXT NOT NULL REFERENCES captures(identity),
                position INTEGER NOT NULL,
                quantity TEXT NOT NULL,
                operation TEXT NOT NULL,
                implementation TEXT NOT NULL,
                timing_scope TEXT NOT NULL,
                features TEXT NOT NULL,
                duration_ns INTEGER NOT NULL CHECK(duration_ns >= 0),
                warmup INTEGER NOT NULL,
                PRIMARY KEY(capture, position, quantity)
            );
            CREATE TABLE IF NOT EXISTS models (
                deployment TEXT PRIMARY KEY,
                responses TEXT NOT NULL
            );
            """
        )

    def close(self):
        self.connection.close()

    def catalog(self) -> dict:
        return {
            "captures": self.connection.execute("SELECT count(*) FROM captures").fetchone()[0],
            "measurements": self.connection.execute("SELECT count(*) FROM measurements").fetchone()[0],
            "memory_observations": self.connection.execute(
                "SELECT count(*) FROM captures WHERE json_type(metadata, '$.memory') = 'object'"
            ).fetchone()[0],
            "deployments": [
                {"deployment": json.loads(deployment), "responses": json.loads(responses)}
                for deployment, responses in self.connection.execute("SELECT deployment, responses FROM models")
            ],
        }

    def memory_evidence(self, deployment: dict) -> list[dict]:
        # Memory observations are independent facts, never time responses.
        rows = self.connection.execute(
            "SELECT identity, json_extract(metadata, '$.memory') FROM captures "
            "WHERE json_type(metadata, '$.memory') = 'object' AND json_extract(metadata, '$.deployment') = ? "
            "ORDER BY identity",
            (encoded(deployment),),
        )
        evidence = []
        for identity, raw in rows:
            sample = json.loads(raw)
            sample["source"] = {"capture": identity, "origin": sample["source"]}
            evidence.append(sample)
        return evidence

    def selected_models(self, deployment: dict) -> dict | None:
        row = self.connection.execute(
            "SELECT responses FROM models WHERE deployment = ?", (encoded(deployment),)
        ).fetchone()
        evidence = self.memory_evidence(deployment)
        if row is None and not evidence:
            return None
        return {"deployment": deployment, "models": json.loads(row[0]) if row else [], "memory_evidence": evidence}

    def publish_models(self, deployment: dict, models: list[dict]) -> None:
        # One current offline selection; observations remain separate facts.
        with self.connection:
            self.connection.execute(
                "INSERT INTO models VALUES (?, ?) ON CONFLICT(deployment) DO UPDATE SET responses = excluded.responses",
                (encoded(deployment), encoded(models)),
            )

    def capture_metadata(self, path: Path) -> CaptureRecord | None:
        row = self.connection.execute(
            "SELECT c.identity, c.adapter, c.context, c.metadata FROM capture_locations l "
            "JOIN captures c ON c.identity = l.capture WHERE l.path = ?",
            (str(path),),
        ).fetchone()
        if row is None:
            return None
        return CaptureRecord(row[0], row[1], json.loads(row[2]), json.loads(row[3]))

    def import_capture(
        self, path: Path, adapter: str, context: dict, metadata: dict, measurements: Iterable[Measurement]
    ) -> dict:
        origin = encoded(metadata["capture_origin"])
        capture = (adapter, encoded(context), encoded(metadata))
        inserted = reused = 0
        with self.connection:
            existing = self.connection.execute(
                "SELECT identity, adapter, context, metadata FROM captures WHERE origin = ?", (origin,)
            ).fetchone()
            identity = existing[0] if existing is not None else str(path)
            if existing is not None and existing[1:] != capture:
                previous = json.loads(existing[3])
                before = previous.pop("memory", None)
                after = metadata.get("memory")

                # A maintenance host may acquire or lose access to weight headers.
                # Keep a resolved layout on reimport, and allow a missing one to be filled.
                if (
                    existing[1:3] != capture[:2]
                    or not before
                    or not after
                    or previous != {key: value for key, value in metadata.items() if key != "memory"}
                    or "unavailable" not in (before["status"], after["status"])
                ):
                    raise ValueError(f"Capture identity conflicts with stored metadata: {identity}")
                if after["status"] != "unavailable":
                    self.connection.execute(
                        "UPDATE captures SET metadata = ? WHERE identity = ?", (capture[2], identity)
                    )
            location = self.connection.execute(
                "SELECT capture FROM capture_locations WHERE path = ?", (str(path),)
            ).fetchone()
            if location is not None and location[0] != identity:
                raise ValueError(f"Capture location already belongs to another collection: {path}")

            if existing is None:
                self.connection.execute(
                    "INSERT INTO captures(identity, adapter, context, metadata, origin) VALUES (?, ?, ?, ?, ?)",
                    (identity, *capture, origin),
                )
            self.connection.execute("INSERT OR IGNORE INTO capture_locations VALUES (?, ?)", (str(path), identity))
            for sample in measurements:
                key = (identity, sample.position, sample.quantity)
                value = (
                    sample.operation,
                    sample.implementation,
                    sample.timing_scope,
                    encoded(sample.features),
                    sample.duration_ns,
                    int(sample.warmup),
                )
                existing = self.connection.execute(
                    "SELECT operation, implementation, timing_scope, features, duration_ns, warmup "
                    "FROM measurements WHERE capture = ? AND position = ? AND quantity = ?",
                    key,
                ).fetchone()
                if existing is not None:
                    if existing != value:
                        raise ValueError(
                            f"Conflicting measurement: {identity}, line {sample.position}, {sample.quantity}"
                        )
                    reused += 1
                    continue
                self.connection.execute("INSERT INTO measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (*key, *value))
                inserted += 1
        return {"capture": identity, "location": str(path), "inserted": inserted, "reused": reused}

    def samples(self, path: Path) -> tuple[CaptureRecord, list[tuple[str, str, str, dict, int]]]:
        capture = self.capture_metadata(path)
        if capture is None:
            raise ValueError(f"Training capture has not been imported: {path}")
        rows = self.connection.execute(
            "SELECT operation, implementation, timing_scope, features, duration_ns "
            "FROM measurements WHERE capture = ? AND warmup = 0 ORDER BY position, quantity",
            (capture.identity,),
        )
        return (
            capture,
            [
                (operation, implementation, scope, json.loads(features), duration)
                for operation, implementation, scope, features, duration in rows
            ],
        )
