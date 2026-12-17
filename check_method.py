"""Synthetic algebra and layout tests. No downloads or training."""
from types import SimpleNamespace
import numpy as np
import torch
import clean
import position
import train_table2 as train
from frame_exposure import KEEP, views
from frame_advance_model import partition
from extras.lnln_eecr import objective

clean.test()
assert np.all(KEEP[::2] == ~KEEP[1::2])
raw = np.zeros((9, 3, 16), dtype=np.float32)
raw[:, 1, :6] = 1
for i, row in enumerate(raw):
    row[1, :6+i] = 1
    row[0, :6+i] = 500 + np.arange(6+i)
data = SimpleNamespace(d={"text_bert": raw})
for rate in (30, 50, 70):
    position.verify_budget(data, np.arange(len(raw)), rate)
    frac = np.full(len(raw), rate/100)
    a = views(raw, np.random.RandomState(1111), frac)
    b = partition(raw, frac, np.random.RandomState(1111), None, ["random"]*len(raw), {})
    np.testing.assert_array_equal(a, b)
p = torch.linspace(-2, 2, 24).reshape(4, 6)
y = torch.tensor([-1., 0., 1., -2.])
e = train.exposure.errors(p, y[:, None].expand_as(p))
w = clean.weights(e, "ee_cr")
torch.testing.assert_close((w*e).sum(1).mean(), train.advance.dro(e, 0.)[0])
torch.testing.assert_close(objective(p, y), .5*(w*e).sum(1).mean()+.08*clean.cr(p,y,w))
print("Layout budgets, complementary exposures and transfer objective OK")
