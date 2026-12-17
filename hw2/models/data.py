"""Чтение архива и разбиение trainRatings внутри пользователя."""

import csv
import gzip
import hashlib
import shutil
import tarfile
import urllib.request
from array import array
from pathlib import Path

import numpy as np
import orjson
from scipy.sparse import csr_matrix

URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
SHA256 = "fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3"
DATA = Path("data/zen_dataset")


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA.parent / "zen_dataset.tar.gz"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Проверьте архив и скачайте заново по ссылке из DATA.md")
    names = ["user_ratings.gz", "item_meta.gz"]
    if not all((DATA / name).exists() for name in names):
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.isfile() and member.name in [
                    "zen_dataset/" + n for n in names
                ]:
                    path = DATA / Path(member.name).name
                    with tar.extractfile(member) as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)


def rows(filename):
    csv.field_size_limit(100_000_000)
    with gzip.open(DATA / filename, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        yield from reader


def ratings(s):
    # В CSV ключи — строковые числа в одинарных кавычках.
    d = orjson.loads(s.replace("'", '"'))
    if not set(d.values()) <= {0, 1}:
        raise ValueError("Неизвестная оценка")
    return d


def split_train(seed):
    cache = DATA / f"split_{seed}.npz"
    if not cache.exists():
        rng = np.random.default_rng(seed)
        lookup, users = {}, set()
        indices, values, parts, ptr = array("i"), bytearray(), bytearray(), [0]
        for _, uid, train, _ in rows("user_ratings.gz"):
            assert uid not in users
            users.add(uid)
            d = ratings(train)
            indices.extend(lookup.setdefault(k, len(lookup)) for k in d)
            values.extend(d.values())
            n = len(d)
            h = n * 15 // 100
            fold = np.zeros(n, dtype="u1")
            order = rng.permutation(n)
            fold[order[:h]] = 1
            fold[order[h : 2 * h]] = 2
            parts.extend(fold.tobytes())
            ptr.append(len(indices))
        np.savez(
            cache,
            items=np.array(list(lookup), dtype="i8"),
            ptr=np.int32(ptr),
            col=np.asarray(indices),
            y=np.frombuffer(values, "u1"),
            fold=np.frombuffer(parts, "u1"),
        )
    with np.load(cache) as data:
        return tuple(data[k] for k in ("items", "ptr", "col", "y", "fold"))


def catalog_split(raw, size=None):
    items, ptr, col, y, fold = raw
    likes = np.bincount(col[(fold == 0) & (y == 1)], minlength=len(items))
    if size is None:
        size = len(items)
    if not 0 < size <= len(items):
        raise ValueError("Размер каталога вне диапазона")
    selected = np.lexsort((items, -likes))[:size]
    mapping = np.full(len(items), -1, dtype="i4")
    mapping[selected] = np.arange(size)
    ids = mapping[col]
    # В матрицах 0 означает отсутствие оценки, -1 — явную оценку 0.
    matrices = []
    for part in range(3):
        take = (fold == part) & (ids >= 0)
        counts = np.add.reduceat(take, ptr[:-1], dtype="i4")
        mat = csr_matrix(
            (
                np.where(y[take], 1, -1).astype("i1"),
                ids[take],
                np.r_[0, counts.cumsum()],
            ),
            shape=(len(ptr) - 1, size),
        )
        mat.sort_indices()
        matrices.append(mat)
    return items[selected], matrices


def metadata(items):
    pos = {str(k): i for i, k in enumerate(items)}
    titles, bodies = [""] * len(pos), [""] * len(pos)
    for _, key, title, body in rows("item_meta.gz"):
        if key in pos:
            titles[pos[key]] = title.strip()
            bodies[pos[key]] = body.strip()
    return titles, bodies
