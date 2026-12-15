"""Isolated M05 worker. Run only in an empty scratch directory via verify_cosplace.py."""

import hashlib
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

REVISION = "52b56e95ea62245281281f3bafd7b9390d19a0fd"
CHECKPOINT = "ResNet18_512_cosplace.pth"
SHA256 = "db09310a175e325fe25e7a460b41886ab9357b19c41d370a9ed3ed81bc9abf9f"

# Git blob IDs from gmberton/CosPlace at REVISION. Verify before executing.
BLOBS = {
    "eval.py": "064bbdf5cafb32c940b2ef05e0df957dcfb65542",
    "test.py": "5cd4549da7fad4c5d916dd05fe498318344c8ad0",
    "parser.py": "e0ef332dcffadc99379b82de4a82f9d3eaa73c25",
    "commons.py": "b81bb7d9eb8722eb4d25cd0e6a86c6aebd275ef4",
    "datasets/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "datasets/test_dataset.py": "9ca54770eddde83ba3065c51378034c8ecc1ae85",
    "datasets/dataset_utils.py": "cee2f0a610049ca8d3cc4f9a9a8ac553797453d9",
    "cosplace_model/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "cosplace_model/cosplace_network.py": "8d6c62257aab924eed427dd757014fb562d37c86",
    "cosplace_model/layers.py": "ea6b1dfe2bd0b9496a14045b9e1ea1c4183eb1b2",
}


def progress(loader, **kwargs):
    """Display progress without adding visualization or progress dependencies."""
    for i, batch in enumerate(loader, 1):
        yield batch
        if i == 1 or i % 100 == 0 or i == len(loader):
            print(f"Official extraction {i}/{len(loader)} batches", flush=True)


def stage(source: Path, work: Path) -> None:
    for name, blob_id in BLOBS.items():
        content = (source / name).read_bytes()
        header = f"blob {len(content)}\0".encode()
        if hashlib.sha1(header + content).hexdigest() != blob_id:
            raise ValueError(f"{name} does not match CosPlace {REVISION}")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def edit(name, old, new):
        file = work / name
        code = file.read_text()
        if code.count(old) != 1:
            raise ValueError(f"Unexpected source in {name}: {old}")
        file.write_text(code.replace(old, new))

    edit("parser.py", 'choices=["cuda", "cpu"], help="_"', 'choices=["cuda", "cpu", "mps"], help="_"')
    edit("eval.py", "torch.load(args.resume_model)", 'torch.load(args.resume_model, map_location="cpu")')
    edit("eval.py", "model.to(args.device)", "model.requires_grad_(False).to(args.device)")
    edit("test.py", "from tqdm import tqdm", "from __main__ import progress as tqdm")
    edit("test.py", "import visualizations", "")  # --num_preds_to_save 0
    # Observe the actual intermediate arrays; retain the original search and scoring lines.
    edit("test.py", "    del database_descriptors, all_descriptors",
         '    np.save("descriptors.npy", all_descriptors, allow_pickle=False)\n'
         "    del database_descriptors, all_descriptors")
    edit("test.py", "    recalls = recalls / eval_ds.queries_num * 100",
         '    np.savez("search.npz", indices=predictions, distances=_, counts=recalls, allow_pickle=False)\n'
         "    recalls = recalls / eval_ds.queries_num * 100")


def run(hub: Path, root: Path, device: str) -> None:
    if any(Path.cwd().iterdir()):
        raise ValueError("The official worker needs an empty scratch directory")
    torch.hub.set_dir(str(hub))
    checkpoint = hub / "checkpoints" / CHECKPOINT
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected SF-XL weights")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The prepared descriptors require Apple MPS")
    stage(hub / f"gmberton_CosPlace_{REVISION}", Path.cwd())
    sys.path.insert(0, str(Path.cwd()))
    # Load the native libraries in the same order as the M04 CPU search.
    from datasets.test_dataset import TestDataset
    import faiss

    faiss.omp_set_num_threads(1)
    sys.argv = [
        "eval.py", "--test_set_folder", str(root), "--resume_model", str(checkpoint),
        "--backbone", "ResNet18", "--fc_output_dim", "512", "--device", device,
        "--infer_batch_size", "16", "--positive_dist_threshold", "25",
        "--num_workers", "0", "--num_preds_to_save", "0",
    ]
    result = runpy.run_path("eval.py")
    model, ds = result["model"], result["test_ds"]
    if not isinstance(ds, TestDataset) or model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Unexpected upstream model or dataset state")
    positives = ds.get_positives()
    np.savez(
        "official.npz", recalls=result["recalls"], recalls_str=result["recalls_str"],
        cutoffs=result["test"].RECALL_VALUES,
        database_paths=ds.database_paths, query_paths=ds.queries_paths,
        indptr=np.cumsum([0, *map(len, positives)], dtype=np.int64),
        indices=np.concatenate(positives), device=next(model.parameters()).device.type,
        allow_pickle=False,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
