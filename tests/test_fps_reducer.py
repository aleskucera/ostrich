"""FPS contact reducer: the kernels keep exactly the contacts that greedy
farthest-point sampling picks (reference: a direct NumPy transcription of
the algorithm in collision/fps.py's docstring)."""
import numpy as np
import pytest
import warp as wp

from ostrich.contact_processing.fps import FPS_LOCAL
from ostrich.contact_processing.fps import fps_per_pair_kernel
from ostrich.contact_processing.fps import fps_prepare_kernel


def _reference_keep(count, b0, b1, depth, mid, K):
    keep = np.zeros(len(b0), dtype=np.int32)
    pairs = {}
    for c in range(count):
        if b0[c] == -2:
            continue
        pairs.setdefault((b0[c], b1[c]), []).append(c)
    for members in pairs.values():
        seed = max(members, key=lambda j: (depth[j], -j))  # deepest, smallest index on ties
        picked = [seed]
        while len(picked) < min(K, len(members)):
            rest = [j for j in members if j not in picked]
            d = {j: min(np.sum((mid[j] - mid[k]) ** 2) for k in picked) for j in rest}
            picked.append(max(rest, key=lambda j: (d[j], -j)))
        keep[picked] = 1
    return keep


# n_shapes 8: many small pairs (per-thread member list); n_shapes 2: pairs
# of more than FPS_LOCAL contacts (rescan path); K 100: large pairs kept whole.
@pytest.mark.parametrize("K,n_shapes", [(1, 8), (4, 8), (8, 8), (4, 2), (8, 2), (100, 2)])
def test_fps_matches_reference(K, n_shapes):
    rng = np.random.default_rng(K + 10 * n_shapes)
    N_w, N_c, n_bodies = 2, 200, 6
    shape_body = rng.integers(-1, n_bodies, size=(N_w, n_shapes)).astype(np.int32)
    shape_body[:, :2] = [0, 1]  # at least one body pair, so the n_shapes 2 case has big pairs
    counts = np.array([170, 60], dtype=np.int32)
    s0 = rng.integers(0, n_shapes, size=(N_w, N_c)).astype(np.int32)
    s1 = rng.integers(0, n_shapes, size=(N_w, N_c)).astype(np.int32)
    s1[:, ::17] = s0[:, ::17]  # some self-pairs, which take no part
    p0 = rng.normal(size=(N_w, N_c, 3)).astype(np.float32)
    p1 = rng.normal(size=(N_w, N_c, 3)).astype(np.float32)
    n = rng.normal(size=(N_w, N_c, 3))
    n = (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)
    th0 = rng.uniform(0, 0.05, size=(N_w, N_c)).astype(np.float32)
    th1 = rng.uniform(0, 0.05, size=(N_w, N_c)).astype(np.float32)
    q = rng.normal(size=(N_w, n_bodies, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    pose = np.concatenate([rng.normal(size=(N_w, n_bodies, 3)), q], axis=-1).astype(np.float32)

    dev = wp.get_device()
    A = lambda x, dt: wp.array(x, dtype=dt, device=dev)  # noqa: E731
    count_w = A(counts, wp.int32)
    b0 = wp.zeros((N_w, N_c), dtype=wp.int32, device=dev)
    b1 = wp.zeros((N_w, N_c), dtype=wp.int32, device=dev)
    depth = wp.zeros((N_w, N_c), dtype=wp.float32, device=dev)
    mid = wp.zeros((N_w, N_c), dtype=wp.vec3, device=dev)
    mind = wp.zeros((N_w, N_c), dtype=wp.float32, device=dev)
    keep = wp.zeros((N_w, N_c), dtype=wp.int32, device=dev)
    wp.launch(fps_prepare_kernel, dim=(N_w, N_c),
              inputs=[count_w, A(p0, wp.vec3), A(p1, wp.vec3), A(n, wp.vec3), A(s0, wp.int32), A(s1, wp.int32),
                      A(th0, wp.float32), A(th1, wp.float32), A(shape_body, wp.int32), A(pose, wp.transform)],
              outputs=[b0, b1, depth, mid], device=dev)
    wp.launch(fps_per_pair_kernel, dim=(N_w, N_c), inputs=[count_w, b0, b1, depth, mid, K],
              outputs=[mind, keep], device=dev)

    b0n, b1n, dn, mn, kn = b0.numpy(), b1.numpy(), depth.numpy(), mid.numpy(), keep.numpy()
    if n_shapes == 2:  # the rescan path must actually run
        _, sizes = np.unique(np.stack([b0n[0, :counts[0]], b1n[0, :counts[0]]]), axis=1, return_counts=True)
        assert sizes.max() > FPS_LOCAL
    for w in range(N_w):
        ref = _reference_keep(counts[w], b0n[w], b1n[w], dn[w], mn[w].astype(np.float64), K)
        np.testing.assert_array_equal(kn[w], ref)
        assert kn[w, counts[w]:].sum() == 0
