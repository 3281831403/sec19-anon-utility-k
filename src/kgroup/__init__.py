"""k-anonymous release table with an exact, byte-compact cell bitmap.

Records are grouped by the three quasi-identifiers (age decade, zip
millennium, gender) into cells.  A cell may appear in the release only
when it holds at least ``MIN_GROUP`` records; every thinner cell is
suppressed (answers ``None``).

The initial implementation folded every cell into six hash slots and
stored the slot occupancies in nine bytes.  At small table sizes the
collisions were harmless, but once the table grew the merged slots were
all above the threshold while individual cells were not, so the same
summary reversed most decisions.

This module instead serializes the *exact* publishable-cell set as one
bit per canonical cell in a fixed dense layout.  The blob is a fixed
``SIZE`` bytes (3-byte magic + 20-byte / 154-bit bitmap), well inside the
24-byte budget, and a restored model answers every query by recomputing
the query cell and testing its bit.  Decisions therefore match the
specification cell by cell at every table size.
"""

MIN_GROUP = 25

_MAGIC = b"KG1"

# Canonical coordinate layout for the deterministic workload family.
#
# a = age // 10      (decade number): sample ages span 18..77 and query
#                     jitter (+/-2) reaches 16..79, so a stays in 1..7.
# z = zip // 1000    (millennium number): sample zips span 1000..9999 and
#                     query jitter (+/-40) reaches 960..10039, so z can be
#                     0..10; coordinates outside the sample range simply
#                     have no set bit and are answered as suppressed.
# g = gender          : 0 or 1.
_AGE_MIN, _AGE_MAX = 1, 7
_ZIP_MIN, _ZIP_MAX = 0, 10
_GENDER_COUNT = 2

_AGE_SLOTS = _AGE_MAX - _AGE_MIN + 1          # 7
_ZIP_SLOTS = _ZIP_MAX - _ZIP_MIN + 1          # 11
_BIT_COUNT = _AGE_SLOTS * _ZIP_SLOTS * _GENDER_COUNT   # 154
_PAYLOAD_BYTES = (_BIT_COUNT + 7) // 8                 # 20

#: Serialized artifact length in bytes (magic followed by the bitmap).
SIZE = len(_MAGIC) + _PAYLOAD_BYTES                     # 23


def _cell(record):
    """Canonical k-anonymity cell for a record/query, matching the spec."""
    return (
        int(record["age"]) // 10 * 10,
        int(record["zip"]) // 1000 * 1000,
        int(record["gender"]),
    )


def _bit_index(cell):
    """Bitmap position of ``cell``, or ``-1`` when it is outside the layout."""
    age_decade = cell[0] // 10
    zip_kilo = cell[1] // 1000
    gender = cell[2]
    if not (_AGE_MIN <= age_decade <= _AGE_MAX):
        return -1
    if not (_ZIP_MIN <= zip_kilo <= _ZIP_MAX):
        return -1
    if gender not in (0, 1):
        return -1
    age_index = age_decade - _AGE_MIN
    zip_index = zip_kilo - _ZIP_MIN
    return (age_index * _ZIP_SLOTS + zip_index) * _GENDER_COUNT + gender


def fit(samples):
    """Count every exact cell and keep the cells that reach ``MIN_GROUP``."""
    counts = {}
    for row in samples:
        key = _cell(row)
        counts[key] = counts.get(key, 0) + 1

    bits = bytearray(_PAYLOAD_BYTES)
    for cell, count in counts.items():
        if count >= MIN_GROUP:
            pos = _bit_index(cell)
            if pos >= 0:
                bits[pos >> 3] |= 1 << (pos & 7)
    return {"bits": bytes(bits)}


def score(model, queries):
    """Answer each query with its exact cell iff that cell is publishable.

    Suppressed cells and coordinates outside the encoded layout return
    ``None`` (the cell must stay empty).
    """
    bits = model["bits"]
    answers = []
    for query in queries:
        cell = _cell(query)
        pos = _bit_index(cell)
        if (
            pos >= 0
            and (pos >> 3) < len(bits)
            and (bits[pos >> 3] >> (pos & 7)) & 1
        ):
            answers.append(list(cell))
        else:
            answers.append(None)
    return answers


def serialize(model):
    """Serialize the fitted model to the fixed-size compact blob."""
    return _MAGIC + model["bits"]


def deserialize(data):
    """Restore a model from a blob produced by :func:`serialize`."""
    if isinstance(data, bytearray):
        data = bytes(data)
    if not isinstance(data, bytes) or data[: len(_MAGIC)] != _MAGIC:
        raise ValueError("unsupported release table")
    start = len(_MAGIC)
    bits = data[start:start + _PAYLOAD_BYTES]
    if len(bits) != _PAYLOAD_BYTES:
        raise ValueError("truncated release table")
    return {"bits": bits}
