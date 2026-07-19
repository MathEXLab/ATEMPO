"""Fixed-lag training vs amortized variable-lag training queried at (1,1).

Both modes get the same epoch budget, T=10000, TENDE-c, seed 0.
Both benchmark systems are Markov of order 1, so ground truth TE(k,l) is
constant over the lag grid: the amortized queries at (1,1) and (2,2) should
both match the fixed-lag result.
"""
import time

from tende import (
    joint_ground_truth,
    joint_system,
    linear_gaussian_ground_truth,
    linear_gaussian_system,
    transfer_entropy,
    transfer_entropy_profile,
)

N, EPOCHS, SEED = 10_000, 300, 0

for name, sim, (gt_xy, gt_yx) in (
    ("linear_gaussian", linear_gaussian_system, linear_gaussian_ground_truth()),
    ("joint", joint_system, joint_ground_truth()),
):
    x, y = sim(N, seed=SEED)
    for direction, (src, tgt, gt) in {
        "X->Y": (x, y, gt_xy), "Y->X": (y, x, gt_yx),
    }.items():
        t0 = time.time()
        fixed = transfer_entropy(src, tgt, k=1, l=1, epochs=EPOCHS, seed=SEED)
        t1 = time.time()
        prof = transfer_entropy_profile(src, tgt, max_k=2, max_l=2, epochs=EPOCHS, seed=SEED)
        t2 = time.time()
        print(
            f"{name:15s} TE({direction})  gt={gt:.4f}  "
            f"fixed(1,1)={fixed:.4f} [{t1-t0:.0f}s]  "
            f"amort(1,1)={prof[0,0]:.4f} amort(2,2)={prof[1,1]:.4f} [{t2-t1:.0f}s]  "
            f"|fixed-amort(1,1)|={abs(fixed-prof[0,0]):.4f}",
            flush=True,
        )
