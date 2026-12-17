"""SF-XL path order, UTM coordinates and geographic positives."""

from dataclasses import dataclass
from glob import escape, glob
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .cache import DescriptorCache

DEFAULT_ROOT = Path("data/sf_xl/small/test")
RADIUS_M = 25.0


def parse_utm(path: str | Path) -> tuple[float, float]:
    """Read @easting@northing@ from the basename, in meters."""
    fields = Path(path).name.split("@", 3)
    if len(fields) == 4 and fields[0] == "":
        try:
            east, north = float(fields[1]), float(fields[2])
        except ValueError:
            pass
        else:
            if np.isfinite(east) and np.isfinite(north):
                return east, north
    raise ValueError(f"Expected finite @easting@northing@ coordinates in {path}")


@dataclass(frozen=True)
class ImageSplit:
    paths: tuple[str, ...]
    utms: np.ndarray
    ordering: str

    @property
    def image_ids(self) -> tuple[str, ...]:
        """SF-XL basenames identify individual views independently of the local root."""
        return tuple(Path(path).name for path in self.paths)

    @classmethod
    def discover(cls, folder: Path) -> "ImageSplit":
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing SF-XL split directory: {folder}")
        folder = folder.absolute()
        # Match dataset_utils.read_images_paths, including string sorting across
        # nested directories. A supplied list controls order, even if unsorted.
        found = sorted(glob(f"{escape(str(folder))}/**/*.jpg", recursive=True))
        if not found:
            raise ValueError(f"No .jpg images in {folder}")
        sidecar = folder.with_name(folder.name + "_images_paths.txt")
        ordering = "sorted recursive *.jpg"
        if sidecar.exists():
            entries = sidecar.read_text(encoding="utf-8").splitlines()
            listed = [str(folder / entry) for entry in entries]
            if len(listed) != len(found) or set(listed) != set(found):
                raise ValueError(f"{sidecar} must list every split JPEG exactly once")
            found = listed
            ordering = sidecar.name

        base = folder.resolve(strict=True)
        paths = []
        for name in found:
            path = Path(name).resolve(strict=True)
            if not path.is_file() or not path.is_relative_to(base):
                raise ValueError(f"Expected an image file inside {folder}: {name}")
            if path.name != Path(name).name:
                raise ValueError(f"Image alias changes the coordinate filename: {name}")
            paths.append(str(path))
        if len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate image paths in {folder}")
        utms = np.asarray([parse_utm(path) for path in paths], dtype=np.float64)
        return cls(tuple(paths), utms, ordering)


@dataclass(frozen=True)
class SmallTestV1:
    database: ImageSplit
    queries_v1: ImageSplit

    @classmethod
    def load(cls, root: str | Path = DEFAULT_ROOT) -> "SmallTestV1":
        root = Path(root).expanduser().resolve()
        database = ImageSplit.discover(root / "database")
        queries = ImageSplit.discover(root / "queries_v1")
        if set(database.paths).intersection(queries.paths):
            raise ValueError("Database and query paths overlap")
        return cls(database, queries)


@dataclass(frozen=True)
class GroundTruth:
    """Row i spans indices[indptr[i]:indptr[i+1]], including empty rows."""

    database_paths: tuple[str, ...]
    query_paths: tuple[str, ...]
    database_utms: np.ndarray
    query_utms: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray

    @classmethod
    def build(cls, dataset: SmallTestV1) -> "GroundTruth":
        return cls.from_splits(dataset.database, dataset.queries_v1)

    @classmethod
    def from_splits(cls, db: ImageSplit, queries: ImageSplit) -> "GroundTruth":
        # Same Euclidean radius query as CosPlace TestDataset, in float64 UTM.
        neighbors = NearestNeighbors(n_jobs=-1).fit(db.utms)
        rows = neighbors.radius_neighbors(queries.utms, radius=RADIUS_M, return_distance=False)
        indptr = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum([len(row) for row in rows], out=indptr[1:])
        indices = np.concatenate(rows).astype(np.int64, copy=False)
        return cls(db.paths, queries.paths, db.utms, queries.utms, indptr, indices)

    def __post_init__(self) -> None:
        ndb, nq = len(self.database_paths), len(self.query_paths)
        if (
            self.indptr.dtype != np.int64
            or self.indices.dtype != np.int64
            or self.indptr.shape != (nq + 1,)
            or self.indices.ndim != 1
            or self.indptr[0] != 0
            or self.indptr[-1] != len(self.indices)
            or np.any(self.indptr[1:] < self.indptr[:-1])
            or np.any(self.indices < 0)
            or np.any(self.indices >= ndb)
        ):
            raise ValueError("Invalid ground truth offsets or database indices")
        for paths, utms in (
            (self.database_paths, self.database_utms),
            (self.query_paths, self.query_utms),
        ):
            if (not paths or utms.dtype != np.float64
                    or not np.array_equal(utms, [parse_utm(path) for path in paths])):
                raise ValueError("UTM coordinates do not match image paths in row order")

    @property
    def queries_without_positives(self) -> np.ndarray:
        return np.flatnonzero(np.diff(self.indptr) == 0)

    def positives(self, query_index: int) -> np.ndarray:
        if not 0 <= query_index < len(self.query_paths):
            raise IndexError(query_index)
        start, stop = self.indptr[query_index : query_index + 2]
        return self.indices[start:stop]

    def check_alignment(self, database: DescriptorCache, queries_v1: DescriptorCache) -> None:
        if self.database_paths != database.paths or self.query_paths != queries_v1.paths:
            raise ValueError("Descriptor row order does not match ground truth paths")

    def save(self, path: str | Path, *, include_ids: bool = False) -> None:
        ids = {}
        if include_ids:
            ids["database_ids"] = [Path(p).name for p in self.database_paths]
            ids["query_ids"] = [Path(p).name for p in self.query_paths]
        np.savez_compressed(
            path,
            threshold_m=RADIUS_M,
            database_paths=self.database_paths,
            query_paths=self.query_paths,
            database_utms=self.database_utms,
            query_utms=self.query_utms,
            indptr=self.indptr,
            indices=self.indices,
            queries_without_positives=self.queries_without_positives,
            **ids,
        )

    @classmethod
    def load(cls, path: str | Path) -> "GroundTruth":
        with np.load(path, allow_pickle=False) as data:
            if data["threshold_m"].item() != RADIUS_M:
                raise ValueError(f"Expected a {RADIUS_M:g} m positive radius")
            truth = cls(
                tuple(data["database_paths"].tolist()),
                tuple(data["query_paths"].tolist()),
                data["database_utms"],
                data["query_utms"],
                data["indptr"],
                data["indices"],
            )
            if not np.array_equal(data["queries_without_positives"], truth.queries_without_positives):
                raise ValueError("Incorrect list of queries without positives")
            return truth
