"""Greedy farthest-point-sampling contact reducer.

For each (body0, body1) pair, picks K contacts:
  1. Seed: the deepest contact in the pair.
  2. Iteratively pick the contact whose minimum 3D distance to any
     already-picked contact in the pair is maximal.

This is the classic FPS pattern. Compared to ``top_k`` it spreads
survivors across the contact patch instead of keeping only the
deepest cluster, which usually produces a more "tetrahedral" support
polygon — the structure stable contact relies on.

Implementation detail: depth, midpoint and body pair of every contact
are computed once in parallel (``fps_prepare_kernel``); the per-pair
work is then serialized inside one thread (the "pair leader" — the
smallest c_idx in the pair), with a running nearest-pick distance per
contact so each round is one pass (O(K n) per leader, not O(K n^2)).
Pairs with at most K contacts keep all of them. Threads from
different pairs run in parallel and write to disjoint cells of a
keep-mask, so there is no race even though the leader emits multiple
writes for its pair. K is a runtime int — the inner loops use
runtime bounds, which Warp accepts for plain ``for ... in range(...)``.

The compaction step (move kept contacts to the front, decrement
``contact_count``) follows the same pattern as ``top_k.py``: an
atomic-counter scatter into per-reducer scratch buffers, then 8
``wp.copy``s back into ``OstrichContacts``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from .base import ContactReducer
from .config import ContactReductionConfig

if TYPE_CHECKING:
    from ostrich.core.contacts import OstrichContacts
    from ostrich.core.engine_data import EngineData
    from ostrich.core.engine_dims import EngineDimensions
    from ostrich.core.model import OstrichModel


@wp.func
def _resolve_body(world_idx: int, shape_idx: int,
                  shape_body: wp.array(dtype=wp.int32, ndim=2)) -> int:
    if shape_idx < 0:
        return -1
    return shape_body[world_idx, shape_idx]


@wp.func
def _depth_and_midpoint(
    world_idx: int,
    c_idx: int,
    contact_point0: wp.array(dtype=wp.vec3, ndim=2),
    contact_point1: wp.array(dtype=wp.vec3, ndim=2),
    contact_normal: wp.array(dtype=wp.vec3, ndim=2),
    contact_thickness0: wp.array(dtype=wp.float32, ndim=2),
    contact_thickness1: wp.array(dtype=wp.float32, ndim=2),
    body_a: int,
    body_b: int,
    body_pose: wp.array(dtype=wp.transform, ndim=2),
):
    """Return ``(depth, midpoint_world)`` for one contact.

    Depth: ``dot(n, p_b_world − p_a_world)`` after thickness offsets;
    positive when penetrating. Midpoint: 0.5 * (p_a_world + p_b_world)
    after the same offsets — used as the FPS distance metric.
    """
    n = contact_normal[world_idx, c_idx]
    p_a_local = contact_point0[world_idx, c_idx]
    p_b_local = contact_point1[world_idx, c_idx]
    t_a = contact_thickness0[world_idx, c_idx]
    t_b = contact_thickness1[world_idx, c_idx]

    pose_a = wp.transform_identity()
    if body_a >= 0:
        pose_a = body_pose[world_idx, body_a]
    pose_b = wp.transform_identity()
    if body_b >= 0:
        pose_b = body_pose[world_idx, body_b]

    p_a_world = wp.transform_point(pose_a, p_a_local) - t_a * n
    p_b_world = wp.transform_point(pose_b, p_b_local) + t_b * n

    depth = wp.dot(n, p_b_world - p_a_world)
    midpoint = 0.5 * (p_a_world + p_b_world)
    return depth, midpoint


# Pairs with up to this many contacts run FPS on a per-thread member list
# (one pass over the world's contacts); larger pairs rescan the contacts
# each round.
FPS_LOCAL = 64
_vec_local_i = wp.types.vector(length=FPS_LOCAL, dtype=wp.int32)
_vec_local_f = wp.types.vector(length=FPS_LOCAL, dtype=wp.float32)


@wp.kernel
def fps_prepare_kernel(
    contact_count: wp.array(dtype=wp.int32, ndim=1),
    contact_point0: wp.array(dtype=wp.vec3, ndim=2),
    contact_point1: wp.array(dtype=wp.vec3, ndim=2),
    contact_normal: wp.array(dtype=wp.vec3, ndim=2),
    contact_shape0: wp.array(dtype=wp.int32, ndim=2),
    contact_shape1: wp.array(dtype=wp.int32, ndim=2),
    contact_thickness0: wp.array(dtype=wp.float32, ndim=2),
    contact_thickness1: wp.array(dtype=wp.float32, ndim=2),
    shape_body: wp.array(dtype=wp.int32, ndim=2),
    body_pose: wp.array(dtype=wp.transform, ndim=2),
    pair_b0: wp.array(dtype=wp.int32, ndim=2),
    pair_b1: wp.array(dtype=wp.int32, ndim=2),
    depth: wp.array(dtype=wp.float32, ndim=2),
    midpoint: wp.array(dtype=wp.vec3, ndim=2),
):
    """Per contact, in parallel: body pair, depth and midpoint. Contacts
    that take no part (past contact_count, or shape0 == shape1) get
    pair_b0 = -2, which matches no real pair (bodies are >= -1)."""
    world_idx, c_idx = wp.tid()
    pair_b0[world_idx, c_idx] = -2
    pair_b1[world_idx, c_idx] = -2
    if c_idx >= contact_count[world_idx]:
        return
    s0 = contact_shape0[world_idx, c_idx]
    s1 = contact_shape1[world_idx, c_idx]
    if s0 == s1:
        return
    b0 = _resolve_body(world_idx, s0, shape_body)
    b1 = _resolve_body(world_idx, s1, shape_body)
    d, mp = _depth_and_midpoint(
        world_idx, c_idx,
        contact_point0, contact_point1, contact_normal,
        contact_thickness0, contact_thickness1,
        b0, b1, body_pose,
    )
    pair_b0[world_idx, c_idx] = b0
    pair_b1[world_idx, c_idx] = b1
    depth[world_idx, c_idx] = d
    midpoint[world_idx, c_idx] = mp


@wp.kernel
def fps_per_pair_kernel(
    contact_count: wp.array(dtype=wp.int32, ndim=1),
    pair_b0: wp.array(dtype=wp.int32, ndim=2),
    pair_b1: wp.array(dtype=wp.int32, ndim=2),
    depth: wp.array(dtype=wp.float32, ndim=2),
    midpoint: wp.array(dtype=wp.vec3, ndim=2),
    K: wp.int32,
    min_dist_sq: wp.array(dtype=wp.float32, ndim=2),
    keep_mask: wp.array(dtype=wp.int32, ndim=2),
):
    """Per-thread (one per (world, c_idx)). The thread whose c_idx is
    the smallest in its (b0, b1) pair becomes the "pair leader" and
    runs the FPS picking serially inside its thread; other threads in
    the same pair return immediately (their cells of ``keep_mask`` are
    written by the leader).

    Each contact's squared distance to the nearest picked contact is
    kept in ``min_dist_sq`` and updated after every pick, so a round
    costs one pass over the contacts (not one per picked contact).
    Threads from different pairs touch disjoint cells of ``keep_mask``
    and ``min_dist_sq``, so leader-vs-leader races cannot happen.
    ``keep_mask`` must be zeroed by the caller before launch.
    """
    world_idx, c_idx = wp.tid()
    n_count = contact_count[world_idx]
    if c_idx >= n_count:
        return
    b0 = pair_b0[world_idx, c_idx]
    b1 = pair_b1[world_idx, c_idx]
    if b0 == -2:
        return

    # Am I this pair's leader? Smallest c_idx with this (b0, b1).
    for j in range(c_idx):
        if pair_b0[world_idx, j] == b0 and pair_b1[world_idx, j] == b1:
            return

    # Gather the pair's members (ascending c_idx) and find the seed:
    # round 0 picks the deepest contact.
    members = _vec_local_i()
    n_pair = wp.int32(0)
    seed_idx = wp.int32(-1)
    seed_depth = wp.float32(-1.0e30)
    for j in range(c_idx, n_count):
        if pair_b0[world_idx, j] != b0 or pair_b1[world_idx, j] != b1:
            continue
        if n_pair < FPS_LOCAL:
            members[n_pair] = j
        n_pair += 1
        dj = depth[world_idx, j]
        # Tie-break by smallest c_idx for determinism.
        if dj > seed_depth or (dj == seed_depth and j < seed_idx):
            seed_depth = dj
            seed_idx = j
    if seed_idx < 0:
        return

    if n_pair <= FPS_LOCAL:
        # Pairs with at most K contacts keep all of them (FPS would pick
        # every one).
        if n_pair <= K:
            for t in range(n_pair):
                keep_mask[world_idx, members[t]] = 1
            return
        mps = midpoint[world_idx, seed_idx]
        picked = _vec_local_i()
        dist = _vec_local_f()
        for t in range(n_pair):
            j = members[t]
            if j == seed_idx:
                picked[t] = 1
            dist[t] = wp.length_sq(midpoint[world_idx, j] - mps)
        keep_mask[world_idx, seed_idx] = 1
        for r in range(K - 1):
            best_t = wp.int32(-1)
            best_d = wp.float32(-1.0)
            for t in range(n_pair):
                # Ascending t is ascending c_idx: strict > keeps the smallest on ties.
                if picked[t] == 0 and dist[t] > best_d:
                    best_d = dist[t]
                    best_t = t
            if best_t < 0:
                break
            picked[best_t] = 1
            keep_mask[world_idx, members[best_t]] = 1
            mpn = midpoint[world_idx, members[best_t]]
            for t in range(n_pair):
                d_sq = wp.length_sq(midpoint[world_idx, members[t]] - mpn)
                if d_sq < dist[t]:
                    dist[t] = d_sq
        return

    # Large pair (more than FPS_LOCAL contacts): rescan each round.
    if n_pair <= K:
        for j in range(c_idx, n_count):
            if pair_b0[world_idx, j] == b0 and pair_b1[world_idx, j] == b1:
                keep_mask[world_idx, j] = 1
        return
    keep_mask[world_idx, seed_idx] = 1
    mp_new = midpoint[world_idx, seed_idx]
    for j in range(c_idx, n_count):
        if pair_b0[world_idx, j] == b0 and pair_b1[world_idx, j] == b1:
            min_dist_sq[world_idx, j] = wp.length_sq(midpoint[world_idx, j] - mp_new)

    # Rounds 1..K-1: pick the contact farthest from all picked ones,
    # then fold its distance into the running minimum.
    for r in range(K - 1):
        best_idx = wp.int32(-1)
        best_min_dist_sq = wp.float32(-1.0)
        for j in range(c_idx, n_count):
            if pair_b0[world_idx, j] != b0 or pair_b1[world_idx, j] != b1:
                continue
            if keep_mask[world_idx, j] == 1:
                continue
            dj = min_dist_sq[world_idx, j]
            # Tie-break by smallest c_idx.
            if dj > best_min_dist_sq or (dj == best_min_dist_sq and j < best_idx):
                best_min_dist_sq = dj
                best_idx = j
        if best_idx < 0:
            break  # ran out of candidates in this pair
        keep_mask[world_idx, best_idx] = 1
        mp_new = midpoint[world_idx, best_idx]
        for j in range(c_idx, n_count):
            if pair_b0[world_idx, j] != b0 or pair_b1[world_idx, j] != b1:
                continue
            d_sq = wp.length_sq(midpoint[world_idx, j] - mp_new)
            if d_sq < min_dist_sq[world_idx, j]:
                min_dist_sq[world_idx, j] = d_sq


@wp.kernel
def scatter_by_keep_kernel(
    keep_mask: wp.array(dtype=wp.int32, ndim=2),
    contact_count: wp.array(dtype=wp.int32, ndim=1),
    src_point0: wp.array(dtype=wp.vec3, ndim=2),
    src_point1: wp.array(dtype=wp.vec3, ndim=2),
    src_normal: wp.array(dtype=wp.vec3, ndim=2),
    src_shape0: wp.array(dtype=wp.int32, ndim=2),
    src_shape1: wp.array(dtype=wp.int32, ndim=2),
    src_thickness0: wp.array(dtype=wp.float32, ndim=2),
    src_thickness1: wp.array(dtype=wp.float32, ndim=2),
    new_count: wp.array(dtype=wp.int32, ndim=1),
    dst_point0: wp.array(dtype=wp.vec3, ndim=2),
    dst_point1: wp.array(dtype=wp.vec3, ndim=2),
    dst_normal: wp.array(dtype=wp.vec3, ndim=2),
    dst_shape0: wp.array(dtype=wp.int32, ndim=2),
    dst_shape1: wp.array(dtype=wp.int32, ndim=2),
    dst_thickness0: wp.array(dtype=wp.float32, ndim=2),
    dst_thickness1: wp.array(dtype=wp.float32, ndim=2),
):
    world_idx, c_idx = wp.tid()
    if c_idx >= contact_count[world_idx]:
        return
    if keep_mask[world_idx, c_idx] != 1:
        return

    slot = wp.atomic_add(new_count, world_idx, 1)
    dst_point0[world_idx, slot] = src_point0[world_idx, c_idx]
    dst_point1[world_idx, slot] = src_point1[world_idx, c_idx]
    dst_normal[world_idx, slot] = src_normal[world_idx, c_idx]
    dst_shape0[world_idx, slot] = src_shape0[world_idx, c_idx]
    dst_shape1[world_idx, slot] = src_shape1[world_idx, c_idx]
    dst_thickness0[world_idx, slot] = src_thickness0[world_idx, c_idx]
    dst_thickness1[world_idx, slot] = src_thickness1[world_idx, c_idx]


class FPSReducer(ContactReducer):
    """Greedy farthest-point-sampling per-pair contact reduction."""

    def __init__(
        self,
        cfg: ContactReductionConfig,
        ostrich_model: "OstrichModel",
        data: "EngineData",
        dims: "EngineDimensions",
        device: wp.Device,
    ):
        self._K = int(cfg.max_per_pair)
        self._device = device
        self._shape_body = ostrich_model.shape_body
        # body_pose_prev is the current-step pose during load_data.
        self._body_pose = data.body_pose_prev

        N_w = dims.num_worlds
        N_c = dims.contact_count

        with wp.ScopedDevice(device):
            self._keep_mask = wp.zeros((N_w, N_c), dtype=wp.int32)
            self._pair_b0 = wp.zeros((N_w, N_c), dtype=wp.int32)
            self._pair_b1 = wp.zeros((N_w, N_c), dtype=wp.int32)
            self._depth = wp.zeros((N_w, N_c), dtype=wp.float32)
            self._midpoint = wp.zeros((N_w, N_c), dtype=wp.vec3)
            self._min_dist_sq = wp.zeros((N_w, N_c), dtype=wp.float32)
            self._new_count = wp.zeros((N_w,), dtype=wp.int32)
            self._scratch_point0 = wp.zeros((N_w, N_c), dtype=wp.vec3)
            self._scratch_point1 = wp.zeros((N_w, N_c), dtype=wp.vec3)
            self._scratch_normal = wp.zeros((N_w, N_c), dtype=wp.vec3)
            self._scratch_shape0 = wp.zeros((N_w, N_c), dtype=wp.int32)
            self._scratch_shape1 = wp.zeros((N_w, N_c), dtype=wp.int32)
            self._scratch_thickness0 = wp.zeros((N_w, N_c), dtype=wp.float32)
            self._scratch_thickness1 = wp.zeros((N_w, N_c), dtype=wp.float32)

    def apply(self, contacts: "OstrichContacts") -> None:
        N_w = contacts.num_worlds
        N_c = contacts.max_contacts

        # FPS kernel reads-AND-writes keep_mask, so it must start zeroed.
        self._keep_mask.zero_()

        wp.launch(
            kernel=fps_prepare_kernel,
            dim=(N_w, N_c),
            inputs=[
                contacts.contact_count,
                contacts.contact_point0,
                contacts.contact_point1,
                contacts.contact_normal,
                contacts.contact_shape0,
                contacts.contact_shape1,
                contacts.contact_thickness0,
                contacts.contact_thickness1,
                self._shape_body,
                self._body_pose,
            ],
            outputs=[self._pair_b0, self._pair_b1, self._depth, self._midpoint],
            device=self._device,
        )
        wp.launch(
            kernel=fps_per_pair_kernel,
            dim=(N_w, N_c),
            inputs=[
                contacts.contact_count,
                self._pair_b0,
                self._pair_b1,
                self._depth,
                self._midpoint,
                self._K,
            ],
            outputs=[self._min_dist_sq, self._keep_mask],
            device=self._device,
        )

        self._new_count.zero_()
        wp.launch(
            kernel=scatter_by_keep_kernel,
            dim=(N_w, N_c),
            inputs=[
                self._keep_mask,
                contacts.contact_count,
                contacts.contact_point0,
                contacts.contact_point1,
                contacts.contact_normal,
                contacts.contact_shape0,
                contacts.contact_shape1,
                contacts.contact_thickness0,
                contacts.contact_thickness1,
            ],
            outputs=[
                self._new_count,
                self._scratch_point0,
                self._scratch_point1,
                self._scratch_normal,
                self._scratch_shape0,
                self._scratch_shape1,
                self._scratch_thickness0,
                self._scratch_thickness1,
            ],
            device=self._device,
        )

        wp.copy(contacts.contact_count, self._new_count)
        wp.copy(contacts.contact_point0, self._scratch_point0)
        wp.copy(contacts.contact_point1, self._scratch_point1)
        wp.copy(contacts.contact_normal, self._scratch_normal)
        wp.copy(contacts.contact_shape0, self._scratch_shape0)
        wp.copy(contacts.contact_shape1, self._scratch_shape1)
        wp.copy(contacts.contact_thickness0, self._scratch_thickness0)
        wp.copy(contacts.contact_thickness1, self._scratch_thickness1)
