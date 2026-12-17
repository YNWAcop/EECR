"""Evaluate the validation-selected checkpoint. No model fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import train_table2 as train
from frame_protocol import Views, RATES
from frame_collision import predict


@torch.no_grad()
def evaluate(folder, independent=False):
    report = json.loads((folder / "valid.json").read_text())
    cfg = report["config"]
    ds = cfg["dataset"]
    ckpt = train.load(folder / "best.pt", cfg)
    train.check(ckpt["epoch"] == report["epoch"], "Wrong checkpoint epoch")
    raw = train.inputs(ds, ("valid", "test"))
    valid, test = Views(raw["valid"]), Views(raw["test"])
    train.check(valid.signature() == cfg["valid"], "Validation protocol changed")
    net = train.make_model(cfg["mode"], test.d["vision"].shape[-1], test.d["audio"].shape[-1])
    net.load_state_dict(ckpt["net"])
    net.cuda().eval()
    with np.load(folder / "valid.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(valid.ids, saved["ids"])
        np.testing.assert_allclose(predict(net, valid, .5), saved["p"][5], atol=5e-5, rtol=5e-5)
    if independent:
        for k in (1, 2):
            test.u[k] = np.random.RandomState([1111, k]).uniform(size=test.u[k].shape)
    p = np.stack([predict(net, test, r) for r in RATES])
    values = np.stack([train.score(test.y, row, ds) for row in p])
    train.check(p.shape == (10, test.n) and np.isfinite(values).all(), "Invalid predictions")
    metrics = dict(zip(train.protocol.KEYS, values.mean(0).tolist()))
    stem = "independent" if independent else "test"
    result = dict(config=cfg, epoch=report["epoch"], metrics=metrics, rates=RATES.tolist(),
                  by_rate=values.tolist(), independent=independent, protocol=test.signature())
    np.savez_compressed(folder / (stem + ".npz"), p=p, y=test.y, ids=test.ids, rates=RATES)
    (folder / (stem + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False))
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    evaluate(args.folder, args.independent)
