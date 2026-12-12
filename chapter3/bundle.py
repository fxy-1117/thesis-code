"""File formats used by the Chapter 3 experiments."""
import csv
import gzip
import hashlib
import json


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save(path, value):
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with path.open("xb") as stream:
        if path.suffix == ".gz":
            with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=5) as out:
                out.write(payload)
        else:
            stream.write(payload + b"\n")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(path):
    files = sorted((p.relative_to(path.parent).as_posix(), file_hash(p)) for p in path.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    return hashlib.sha256(json.dumps(files, separators=(",", ":")).encode()).hexdigest()


def rows_hash(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    return h.hexdigest()


def write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
