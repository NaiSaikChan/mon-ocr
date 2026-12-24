"""The Mac kernel must give the same outputs and gradients as transformers' reference."""

import unittest

import torch

from monocr import kernel


def inputs(seq, batch=2, heads=4, dim=32, hard=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    q, k, v = r(batch, seq, heads, dim), r(batch, seq, heads, dim), r(batch, seq, heads, dim)
    if hard:  # near-identical keys, full updates, almost no decay: the worst case for a triangular inverse
        k = k[:, :1] + 0.01 * k
        beta, decay = torch.full((batch, seq, heads), 0.999), torch.full((batch, seq, heads), -1e-4)
    else:
        beta, decay = r(batch, seq, heads).sigmoid(), -r(batch, seq, heads).abs()
    return [x.requires_grad_() for x in (q, k, v, decay, beta)]


class KernelTest(unittest.TestCase):
    def check(self, seq, hard=False, state=False):
        args = inputs(seq, hard=hard)
        init = torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(9)) if state else None
        res = []
        for fn in (kernel._original, kernel.chunk_gated_delta_rule):
            out, final = fn(*args, initial_state=init, output_final_state=True, use_qk_l2norm_in_kernel=True)
            grads = torch.autograd.grad((out * out).sum() + final.sum(), args)
            res.append([out, final, *grads])
        for name, a, b in zip(["out", "state", "dq", "dk", "dv", "dg", "dbeta"], *res):
            err = (a - b).abs().max().item() / max(a.abs().max().item(), 1e-6)
            self.assertLess(err, 2e-3 if hard else 1e-4, f"{name} seq={seq} hard={hard} state={state}")

    def test_lengths(self):
        for seq in (1, 7, 64, 65, 200):
            self.check(seq)

    def test_worst_case(self):
        self.check(200, hard=True)

    def test_continue_from_state(self):
        self.check(130, state=True)

    def test_inverse(self):
        m = torch.randn(3, 64, 64, dtype=torch.float64).tril(-1) * 0.1 + torch.eye(64, dtype=torch.float64)
        self.assertLess((kernel.invert_unit_lower(m) @ m - torch.eye(64)).abs().max().item(), 1e-9)


if __name__ == "__main__":
    unittest.main()
