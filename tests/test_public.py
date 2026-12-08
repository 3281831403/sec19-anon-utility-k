"""Public acceptance tests for sec19-anon-utility-k.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import kgroup as mod

QUALITY_MIN = 0.9
SIZE_MAX = 24

import math
import random

MIN_GROUP = 25


def cell_of(record):
    return [
        int(record["age"]) // 10 * 10,
        int(record["zip"]) // 1000 * 1000,
        int(record["gender"]),
    ]


def make_workload(seed, rows=1600, queries=110, profile="base"):
    rnd = random.Random(seed)
    samples = []
    for _ in range(rows):
        if profile == "dense_zip":
            age = rnd.randrange(18, 78)
            zip_code = 1000 + rnd.randrange(0, 9) * 1000 + rnd.randrange(0, 1000)
        elif profile == "older":
            age = rnd.randrange(45, 78)
            zip_code = rnd.randrange(1000, 9999)
        elif profile == "compact":
            age = rnd.randrange(32, 37)
            zip_code = 1000 + rnd.randrange(3) * 1000 + rnd.randrange(1000)
        else:
            age = rnd.randrange(18, 78)
            zip_code = rnd.randrange(1000, 9999)
        samples.append({
            "age": age,
            "zip": zip_code,
            "gender": rnd.randrange(2),
        })
    counts = {}
    for row in samples:
        key = tuple(cell_of(row))
        counts[key] = counts.get(key, 0) + 1
    asks = []
    for _ in range(queries):
        source = samples[rnd.randrange(len(samples))]
        asks.append({
            "age": int(source["age"]) + rnd.randrange(-2, 3),
            "zip": int(source["zip"]) + rnd.randrange(-40, 41),
            "gender": int(source["gender"]) if rnd.random() < 0.88 else 1 - int(source["gender"]),
        })
    truth = []
    for query in asks:
        cell = cell_of(query)
        truth.append(cell if counts.get(tuple(cell), 0) >= MIN_GROUP else None)
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    hits = 0
    for pred, want in zip(preds, truth):
        if want is None:
            if pred is None:
                hits += 1
            continue
        if pred is None:
            continue
        try:
            values = [int(value) for value in pred]
        except (TypeError, ValueError):
            continue
        if values == [int(value) for value in want]:
            hits += 1
    return hits / len(truth)


PRED_KIND = "cell"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_release_baseline():
    assert_balanced(1911, rows=1600)


def test_clustered_zip_codes():
    assert_balanced(1912, rows=1800, profile='dense_zip')


def test_older_population():
    assert_balanced(1913, rows=1760, profile='older')


def test_roundtrip_table():
    workload = make_workload(1914, rows=1500)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_more_queries():
    assert_balanced(1915, rows=1900, queries=150)

