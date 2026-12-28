"""Check that data.carry_meshes=false changes nothing a model reads.

Args: <set.hdf5> <set name>. Loads the test loader with and without the meshes from
the same seed, compares every other field of every pot, and prints the seconds taken.
Exit 1 on any difference. CPU only.
"""
import sys
import time
from pathlib import Path

import hydra
import lightning as L
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run(root, name, carry, pause):
    with hydra.initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = hydra.compose("eval", overrides=[
            "experiment=denoiser_flow_matching", f"data.data_root={root}", f"data.categories=['{name}']",
            "data.min_parts=2", "data.max_parts=20", "data.batch_size=1", "data.num_workers=4",
            "data.multi_ref=False", "++data.random_anchor=false", f"++data.carry_meshes={str(carry).lower()}"])
    L.seed_everything(1, workers=True)
    dm = hydra.utils.instantiate(cfg.data)
    dm.setup("test")
    out, start = [], time.time()
    for batch in dm.test_dataloader():
        assert ("meshes" in batch) == carry
        out.append({k: v for k, v in batch.items() if k != "meshes"})
        del batch
        time.sleep(pause)
    print(f"carry_meshes={carry}: {len(out)} pots, {time.time() - start:.0f}s", flush=True)
    return out


def main():
    root, name = sys.argv[1:3]
    # The pause lets the loader queue fill, as it does behind the GPU.
    without = run(root, name, False, 8)
    if len(sys.argv) > 3:
        return 0
    with_ = run(root, name, True, 0)
    bad = 0
    if len(without) != len(with_):
        bad += 1
    for a, b in zip(without, with_):
        if a.keys() != b.keys():
            bad += 1
        for k in a:
            same = torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k]
            if not same:
                bad += 1
                print("DIFFERENT", a["name"], k)
    print(f"{bad} difference(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
