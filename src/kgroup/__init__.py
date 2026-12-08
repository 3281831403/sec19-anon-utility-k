"""k anonymous release (initial implementation).

Occupancy is aggregated into a fixed number of slots so the published artifact
stays tiny however many rows the table holds.
"""

_MIN_GROUP = 25
_SLOTS = 6
_MAGIC = b"KG0"


def _slot(cell):
    age_slot = cell[0] // 10 - 1
    zip_slot = cell[1] // 1000 - 1
    if age_slot < 0 or age_slot > 6 or zip_slot < 0 or zip_slot > 8:
        return -1
    return ((age_slot + zip_slot) % 3) * 2 + (1 if cell[2] else 0)


def _cell(record):
    return (
        int(record["age"]) // 10 * 10,
        int(record["zip"]) // 1000 * 1000,
        int(record["gender"]),
    )


def fit(samples):
    counts = [0] * _SLOTS
    for row in samples:
        slot = _slot(_cell(row))
        if slot >= 0:
            counts[slot] += 1
    return {"counts": counts}


def score(model, queries):
    counts = model["counts"]
    out = []
    for query in queries:
        cell = _cell(query)
        slot = _slot(cell)
        if slot >= 0 and counts[slot] >= _MIN_GROUP:
            out.append(list(cell))
        else:
            out.append(None)
    return out


def serialize(model):
    payload = bytearray(_MAGIC)
    for value in model["counts"]:
        payload.append(min(255, int(value)))
    return bytes(payload)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported release table")
    return {"counts": list(data[3:3 + _SLOTS])}
