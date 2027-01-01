"""Count original editor mechanics in a local installation. No game data is exported."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import struct


def table(root, folder, name, fields):
    """Read only the short numeric/category columns needed for the report."""
    path = next((p for p in (root / folder).iterdir() if p.name.lower() == f"{name}.dbf".lower()), None)
    if path is None:
        raise FileNotFoundError(root / folder / (name + ".dbf"))
    with path.open("rb") as stream:
        count, header, size = struct.unpack_from("<IHH", stream.read(32), 4)
        offsets = {}
        column = 1
        for _ in range((header - 33) // 32):
            desc = stream.read(32)
            label = desc[:11].split(b"\0")[0].decode("ascii")
            offsets[label] = slice(column, column + desc[16])
            column += desc[16]
        if column != size or set(fields) - offsets.keys():
            raise ValueError(f"Unexpected DBF layout in {path}")
        stream.seek(header)
        for _ in range(count):
            row = stream.read(size)
            if len(row) != size:
                raise ValueError(f"Truncated file {path}")
            if row[:1] == b"*":
                continue
            yield tuple(row[offsets[field]].strip(b" \x00").decode("ascii") for field in fields)


def describe(groups):
    counts, occurrences, maps = Counter(), Counter(), defaultdict(set)
    for (scenario, _), names in groups.items():
        counts.update(set(names))
        occurrences.update(names)
        for name in set(names):
            maps[name].add(scenario)
    for name in sorted(counts, key=lambda x: (-counts[x], x)):
        print(f"{name:38} {counts[name]:6} {len(maps[name]):6} {occurrences[name]:7}")


def report(root):
    key = ("NO_SCEN", "ID")
    maps = {s for (s,) in table(root, "Scens", "Sinfo", ("NO_SCEN",))}
    events = {
        (s, e): once for s, e, once in table(root, "Scens", "SEvent", (*key, "OCCUR_ONCE")) if s in maps
    }

    def categories(source, catalog):
        labels = {n: s.removeprefix("L_") for n, s in table(root, "Globals", catalog, ("ID", "TEXT"))}
        result = defaultdict(list)
        for s, e, code in table(root, "Scens", source, (*key, "CATEGORY")):
            if (s, e) in events:
                result[s, e].append(labels[code])
        return result

    conditions = categories("SEvCond", "LEvCond")
    effects = categories("SEvEffec", "LEvEffct")
    playable = {k: [a for a in v if a != "POPUP"] for k, v in effects.items() if set(v) - {"POPUP"}}
    triggers = {k: conditions[k] for k in playable}
    pairs = {k: [f"{t} -> {a}" for t in triggers[k] for a in v] for k, v in playable.items()}
    print(f"{len(maps)} scenarios, {len({s for s, _ in events})} with events, {len(events)} event IDs")
    print(f"{len(playable)} with gameplay effects, {sum(events[k] == 'T' for k in playable)} one-shot")
    print(f"{'Condition, effect or pair':38} Events   Maps    Rows")
    describe(triggers)
    describe(playable)
    describe(pairs)
    orders = {n: s.removeprefix("L_") for n, s in table(root, "Globals", "LOrder", ("ID", "TEXT"))}
    changes = defaultdict(list)
    for s, e, code, order in table(root, "Scens", "SEvEffec", (*key, "CATEGORY", "ORDER")):
        if (s, e) in playable and code == "18":
            changes[s, e].append(orders[order])
    describe(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="Local game folder containing Scens and Globals")
    report(parser.parse_args().game)
