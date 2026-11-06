import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "src")]

from grpo_loss import LossCfg, group_advantages, token_loss
from lifemate.llm import THINK_CLOSE, BudgetForcing


def test_advantage():
    adv = group_advantages({"a": [1, 0, 1, 1, 0, 1, 0, 0], "b": [1] * 8, "c": [0] * 8, "d": [0.5, 1.0]})
    assert set(adv) == {"a", "d"}, adv
    assert adv["a"] == [0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5]
    assert adv["d"] == [-0.25, 0.25]


def test_loss_on_policy():
    import torch
    lp_old = torch.tensor([[-1.0, -2.0, -0.5], [-1.0, -1.0, -1.0]])
    lp_new = lp_old.clone().requires_grad_(True)
    adv = torch.tensor([0.5, -0.5])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    loss, st = token_loss(lp_new, lp_old, adv, mask)

    assert abs(loss.item() - 0.1) < 1e-6, loss
    loss.backward()
    g = lp_new.grad
    assert (g[0, :2] < 0).all() and (g[1] > 0).all(), g
    assert g[0, 2] == 0
    assert st["dppo_mask_frac"] == 0 and st["clip_frac"] == 0


def test_dppo_mask_and_clip():
    import torch
    lp_old = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    lp_new = torch.tensor([[-1.0, -0.2, -0.75, -1.0]], requires_grad=True)
    loss, st = token_loss(lp_new, lp_old, torch.tensor([1.0]), torch.tensor([[1, 1, 1, 1]]), LossCfg(delta=0.5))
    loss.backward()
    assert lp_new.grad[0, 1] == 0
    assert abs(st["dppo_mask_frac"] - 0.25) < 1e-6
    lp2 = torch.tensor([[-0.6]], requires_grad=True)
    loss2, st2 = token_loss(lp2, torch.tensor([[-1.0]]), torch.tensor([1.0]), torch.tensor([[1]]))
    loss2.backward()
    assert lp2.grad.abs().item() == 0 and st2["clip_frac"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
