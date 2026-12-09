"""CUDA Graph capture for coupled cloth-and-body (`JointBody` + `BodyDAT`) inference.

JointGraph owns private GPU copies of State, Control, combined cloth+body buffers, and fixed-capacity
raw/all/cloth/cross contact pair buffers, and captures the per-step coupled lifecycle with device-side
`BodyDAT` spatial-hash refresh and pair partitioning.

Because Warp's BVH refit uses stream scratch storage outside CUDA conditional nodes, `refit_body()`
sits in two top-level graph slots (before iteration 0 for `frame_body`, and after iteration 0 for
`target_body`), while subsequent iterations run inside `wp.capture_while` without host round-trips
unless the collider moves again after iteration 0 or a contact buffer capacity overflows.
"""
from dataclasses import replace
from weakref import proxy

import torch
import triton
import warp as wp

from ..collision import BipartiteQuery, GridQuery, pack
from ..energy import cross_contact
from ..state import ContactPairs, ContactSnapshot, State
from ..warp_utils import KernelLauncher, from_torch, stream_from_torch

wp.set_module_options({"enable_backward": False})

# Status buffer layout shared between Python and captured Warp kernels.
ITER_INDEX = wp.constant(0)
_LIMIT = wp.constant(1)
_REFRESH = wp.constant(2)
_BODY_DIRTY = wp.constant(3)
_UPDATES = wp.constant(4)
_DETECTIONS = wp.constant(5)
_UPDATED = wp.constant(6)
_ALL_VT = wp.constant(7)
_ALL_EE = wp.constant(8)
_CLOTH_VT = wp.constant(9)
_CLOTH_EE = wp.constant(10)
_CROSS_VT = wp.constant(11)
_CROSS_EE = wp.constant(12)
_STATUS_SIZE = 13


def _alloc_pairs(vt_cap: int, ee_cap: int, device: torch.device) -> ContactPairs:
    return ContactPairs(
        torch.empty(vt_cap, dtype=torch.int32, device=device),
        torch.empty(vt_cap, dtype=torch.int32, device=device),
        torch.empty(ee_cap, dtype=torch.int32, device=device),
        torch.empty(ee_cap, dtype=torch.int32, device=device),
    )


def _pair_capacity(count: int, floor: int, reserve: int = 0) -> int:
    return max(2 * triton.next_power_of_2(max(count, floor)), reserve)


@wp.kernel
def _begin_step_status(
    status: wp.array[int],
    prepare_pending: wp.array[int],
    targets_dirty: wp.array[int],
    first_iter_cond: wp.array[int],
    condition: wp.array[int],
    finish_flag: wp.array[int],
    limit: int,
    do_finish: int,
):
    status[ITER_INDEX] = 0
    status[_LIMIT] = limit
    status[_REFRESH] = 0
    status[_BODY_DIRTY] = 0
    status[_DETECTIONS] = 0
    status[_UPDATED] = 0
    prepare_pending[0] = 1
    targets_dirty[0] = 0
    first_iter_cond[0] = 0
    condition[0] = 0
    finish_flag[0] = do_finish


@wp.kernel
def _resume_step_status(
    status: wp.array[int],
    prepare_pending: wp.array[int],
    targets_dirty: wp.array[int],
    first_iter_cond: wp.array[int],
    condition: wp.array[int],
    finish_flag: wp.array[int],
    limit: int,
    do_finish: int,
):
    status[_LIMIT] = limit
    status[_DETECTIONS] = 0
    status[_UPDATED] = 0
    prepare_pending[0] = 0
    targets_dirty[0] = status[_BODY_DIRTY]
    status[_REFRESH] = 0
    status[_BODY_DIRTY] = 0
    first_iter_cond[0] = wp.int32(status[ITER_INDEX] < limit)
    condition[0] = 0
    finish_flag[0] = do_finish


@wp.kernel
def _check_interval_refresh(status: wp.array[int], interval: int, flag: wp.array[int]):
    flag[0] = wp.int32(interval > 0 and status[_UPDATES] >= interval and status[_REFRESH] == 0)


@wp.kernel
def _post_prepare(proj_refresh: wp.array[int], in_graph_refresh: int, status: wp.array[int]):
    if status[_REFRESH] == 0:
        status[_UPDATES] += 1
    status[ITER_INDEX] = 0
    if in_graph_refresh == 0 and proj_refresh[0] != 0:
        status[_REFRESH] = 1


@wp.kernel
def _finalize_prepare(
    status: wp.array[int],
    prepare_pending: wp.array[int],
    targets_dirty: wp.array[int],
    first_iter_cond: wp.array[int],
    condition: wp.array[int],
):
    ok = status[_REFRESH] == 0
    status[_BODY_DIRTY] = wp.int32(not ok)
    targets_dirty[0] = wp.int32(ok)
    first_iter_cond[0] = wp.int32(ok and status[_LIMIT] > 0)
    condition[0] = 0
    prepare_pending[0] = 0


@wp.kernel
def _accept_joint(
    previous_cloth: wp.array[wp.vec3],
    projected: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
    scale: wp.array[wp.vec3],
    nv: int,
    nb: int,
    candidate: wp.array[wp.vec3],
    body_positions: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
    log_scale: wp.array[wp.vec3],
    proj_refresh: wp.array[int],
    in_graph_refresh: int,
    is_loop: int,
    status: wp.array[int],
    condition: wp.array[int],
    max_log_scale: float,
):
    i = wp.tid()
    if status[_REFRESH] != 0:
        if i == 0 and is_loop != 0:
            condition[0] = 0
        return
    if i < nv:
        prop = projected[i]
        last_update[i] = prop - previous_cloth[i]
        last_gradient[i] = gradient[i]
        candidate[i] = prop
    if i < nb:
        body_positions[i] = projected[nv + i]
    if i < log_scale.shape[0]:
        s = scale[i]
        log_scale[i] = wp.vec3(
            wp.min(s[0], max_log_scale),
            wp.min(s[1], max_log_scale),
            wp.min(s[2], max_log_scale),
        )
    if i == 0:
        status[ITER_INDEX] += 1
        status[_UPDATES] += 1
        if in_graph_refresh == 0 and proj_refresh[0] != 0:
            status[_REFRESH] = 1
        moved = proj_refresh[1]
        status[_BODY_DIRTY] = moved
        if is_loop != 0:
            condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT] and status[_REFRESH] == 0 and moved == 0)


@wp.kernel
def _finalize_first_iter(
    status: wp.array[int],
    first_iter_cond: wp.array[int],
    targets_dirty: wp.array[int],
    condition: wp.array[int],
):
    first_iter_cond[0] = 0
    if status[_REFRESH] != 0:
        targets_dirty[0] = 0
        condition[0] = 0
    else:
        targets_dirty[0] = status[_BODY_DIRTY]
        status[_BODY_DIRTY] = 0
        condition[0] = wp.int32(status[ITER_INDEX] < status[_LIMIT])


@wp.kernel
def _check_raw_capacity(
    summary: wp.array[wp.int64],
    large_summary: wp.array[wp.int64],
    raw_vt_cap: int,
    raw_ee_cap: int,
    vt_row_cap: int,
    ee_row_cap: int,
    vt_unbounded: bool,
    ee_unbounded: bool,
    raw_l_vt_cap: int,
    raw_l_ee_cap: int,
    l_vt_row_cap: int,
    l_ee_row_cap: int,
    raw_counts: wp.array[int],
    part_overflow: wp.array[int],
    safe: wp.array[int],
    status: wp.array[int],
    condition: wp.array[int],
):
    vt_total = summary[0]
    vt_max_row = summary[1]
    ee_total = summary[2]
    ee_max_row = summary[3]
    l_vt_total = large_summary[0]
    l_vt_max = large_summary[1]
    l_ee_total = large_summary[2]
    l_ee_max = large_summary[3]
    fits = vt_total <= wp.int64(raw_vt_cap) and ee_total <= wp.int64(raw_ee_cap)
    fits = fits and (not vt_unbounded or vt_max_row <= wp.int64(vt_row_cap))
    fits = fits and (not ee_unbounded or ee_max_row <= wp.int64(ee_row_cap))
    fits = fits and l_vt_total <= wp.int64(raw_l_vt_cap) and l_ee_total <= wp.int64(raw_l_ee_cap)
    fits = fits and l_vt_max <= wp.int64(l_vt_row_cap) and l_ee_max <= wp.int64(l_ee_row_cap)
    safe[0] = wp.int32(fits)
    if not fits:
        status[_REFRESH] = 1
        condition[0] = 0
        return
    raw_counts[0] = wp.int32(vt_total)
    raw_counts[1] = wp.int32(ee_total)
    raw_counts[2] = wp.int32(l_vt_total)
    raw_counts[3] = wp.int32(l_ee_total)
    part_overflow[0] = 0
    status[_ALL_VT] = 0
    status[_ALL_EE] = 0
    status[_CLOTH_VT] = 0
    status[_CLOTH_EE] = 0
    status[_CROSS_VT] = 0
    status[_CROSS_EE] = 0


@wp.kernel(grid_stride=False)
def _partition_vt(
    raw_v: wp.array[wp.int32],
    raw_f: wp.array[wp.int32],
    face_map: wp.array[wp.int32],
    surface: wp.array[wp.bool],
    nv: int,
    nf: int,
    self_contact: int,
    raw_counts: wp.array[int],
    stride: int,
    all_v: wp.array[wp.int32],
    all_f: wp.array[wp.int32],
    all_cap: int,
    all_counts: wp.array[int],
    cloth_v: wp.array[wp.int32],
    cloth_f: wp.array[wp.int32],
    cloth_cap: int,
    cloth_counts: wp.array[int],
    cross_v: wp.array[wp.int32],
    cross_f: wp.array[wp.int32],
    cross_cap: int,
    cross_counts: wp.array[int],
    overflow: wp.array[int],
):
    total = raw_counts[0]
    has_map = face_map.shape[0] > 0
    for i in range(wp.tid(), total, stride):
        v = raw_v[i]
        f = raw_f[i]
        if not surface[v]:
            continue
        v_cloth = v < nv
        f_cloth = f < nf
        if self_contact == 0 and not (v_cloth or f_cloth):
            continue
        if has_map:
            f = face_map[f]
        idx = wp.atomic_add(all_counts, 0, 1)
        if idx < all_cap:
            all_v[idx] = v
            all_f[idx] = f
        else:
            wp.atomic_max(overflow, 0, 1)
        if v_cloth and f_cloth:
            c_idx = wp.atomic_add(cloth_counts, 0, 1)
            if c_idx < cloth_cap:
                cloth_v[c_idx] = v
                cloth_f[c_idx] = f
            else:
                wp.atomic_max(overflow, 0, 1)
        elif (not v_cloth) and f_cloth:
            x_idx = wp.atomic_add(cross_counts, 0, 1)
            if x_idx < cross_cap:
                cross_v[x_idx] = v
                cross_f[x_idx] = f
            else:
                wp.atomic_max(overflow, 0, 1)


@wp.kernel(grid_stride=False)
def _partition_ee(
    raw_a: wp.array[wp.int32],
    raw_b: wp.array[wp.int32],
    edge_map: wp.array[wp.int32],
    ne: int,
    self_contact: int,
    raw_counts: wp.array[int],
    stride: int,
    all_a: wp.array[wp.int32],
    all_b: wp.array[wp.int32],
    all_cap: int,
    all_counts: wp.array[int],
    cloth_a: wp.array[wp.int32],
    cloth_b: wp.array[wp.int32],
    cloth_cap: int,
    cloth_counts: wp.array[int],
    cross_a: wp.array[wp.int32],
    cross_b: wp.array[wp.int32],
    cross_cap: int,
    cross_counts: wp.array[int],
    overflow: wp.array[int],
):
    total = raw_counts[1]
    has_map = edge_map.shape[0] > 0
    for i in range(wp.tid(), total, stride):
        ea = raw_a[i]
        eb = raw_b[i]
        a_cloth = ea < ne
        b_cloth = eb < ne
        if self_contact == 0 and not (a_cloth or b_cloth):
            continue
        if has_map:
            ea = edge_map[ea]
            eb = edge_map[eb]
        idx = wp.atomic_add(all_counts, 1, 1)
        if idx < all_cap:
            all_a[idx] = ea
            all_b[idx] = eb
        else:
            wp.atomic_max(overflow, 0, 1)
        if a_cloth and b_cloth:
            c_idx = wp.atomic_add(cloth_counts, 1, 1)
            if c_idx < cloth_cap:
                cloth_a[c_idx] = ea
                cloth_b[c_idx] = eb
            else:
                wp.atomic_max(overflow, 0, 1)
        elif a_cloth and (not b_cloth):
            x_idx = wp.atomic_add(cross_counts, 1, 1)
            if x_idx < cross_cap:
                cross_a[x_idx] = ea
                cross_b[x_idx] = eb
            else:
                wp.atomic_max(overflow, 0, 1)


@wp.kernel(grid_stride=False)
def _append_large_vt(
    raw_v: wp.array[wp.int32],
    raw_f: wp.array[wp.int32],
    large_face_map: wp.array[wp.int32],
    raw_counts: wp.array[int],
    stride: int,
    all_v: wp.array[wp.int32],
    all_f: wp.array[wp.int32],
    all_cap: int,
    all_counts: wp.array[int],
    overflow: wp.array[int],
):
    total = raw_counts[2]
    for i in range(wp.tid(), total, stride):
        idx = wp.atomic_add(all_counts, 0, 1)
        if idx < all_cap:
            all_v[idx] = raw_v[i]
            all_f[idx] = large_face_map[raw_f[i]]
        else:
            wp.atomic_max(overflow, 0, 1)


@wp.kernel(grid_stride=False)
def _append_large_ee(
    raw_a: wp.array[wp.int32],
    raw_b: wp.array[wp.int32],
    large_edge_map: wp.array[wp.int32],
    raw_counts: wp.array[int],
    stride: int,
    all_a: wp.array[wp.int32],
    all_b: wp.array[wp.int32],
    all_cap: int,
    all_counts: wp.array[int],
    cross_a: wp.array[wp.int32],
    cross_b: wp.array[wp.int32],
    cross_cap: int,
    cross_counts: wp.array[int],
    overflow: wp.array[int],
):
    total = raw_counts[3]
    for i in range(wp.tid(), total, stride):
        ea = raw_a[i]
        eb = large_edge_map[raw_b[i]]
        idx = wp.atomic_add(all_counts, 1, 1)
        if idx < all_cap:
            all_a[idx] = ea
            all_b[idx] = eb
        else:
            wp.atomic_max(overflow, 0, 1)
        x_idx = wp.atomic_add(cross_counts, 1, 1)
        if x_idx < cross_cap:
            cross_a[x_idx] = ea
            cross_b[x_idx] = eb
        else:
            wp.atomic_max(overflow, 0, 1)


@wp.kernel
def _finish_partition(
    overflow: wp.array[int],
    all_vt_cap: int,
    all_ee_cap: int,
    cloth_vt_cap: int,
    cloth_ee_cap: int,
    cross_vt_cap: int,
    cross_ee_cap: int,
    status: wp.array[int],
    condition: wp.array[int],
):
    if overflow[0] != 0:
        status[_ALL_VT] = wp.min(status[_ALL_VT], all_vt_cap)
        status[_ALL_EE] = wp.min(status[_ALL_EE], all_ee_cap)
        status[_CLOTH_VT] = wp.min(status[_CLOTH_VT], cloth_vt_cap)
        status[_CLOTH_EE] = wp.min(status[_CLOTH_EE], cloth_ee_cap)
        status[_CROSS_VT] = wp.min(status[_CROSS_VT], cross_vt_cap)
        status[_CROSS_EE] = wp.min(status[_CROSS_EE], cross_ee_cap)
        status[_REFRESH] = 1
        condition[0] = 0
        return
    status[_UPDATED] = 1
    status[_UPDATES] = 0
    status[_DETECTIONS] += 1


@wp.kernel
def _maybe_finish_joint(
    candidate: wp.array[wp.vec3],
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    status: wp.array[int],
    finish_flag: wp.array[int],
    dt: float,
    total_iters: int,
):
    if finish_flag[0] == 0 or status[ITER_INDEX] != total_iters or status[_REFRESH] != 0 or status[_BODY_DIRTY] != 0:
        return
    i = wp.tid()
    previous_velocity[i] = velocity[i]
    velocity[i] = (candidate[i] - positions[i]) / dt
    positions[i] = candidate[i]


class JointGraph:
    """Captured CUDA Graph executing coupled `JointBody` iterations on GPU."""

    def __init__(self, joint_body, state, control):
        # Release graph pools with the owning JointBody, not during a later capture's GC.
        self.joint_body = proxy(joint_body)
        self.solver = proxy(joint_body.solver)
        self.joint = proxy(joint_body.joint)
        self.network = joint_body.solver.inference_network()
        self._launcher = KernelLauncher()
        self.last_status = [0] * _STATUS_SIZE
        self.snapshot_updated_in_graph = False

        self._init_state(joint_body, state, control)
        self._init_contact_buffers(joint_body, state)
        self._capture_graph(state, control)

    def _init_state(self, joint_body, state, control):
        solver = joint_body.solver
        device = state.positions.device
        nv, nb = joint_body.joint.nv, len(joint_body.positions)

        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        cand = state.positions if state.candidate is None else state.candidate
        inert = state.positions if state.inertial is None else state.inertial
        self.state = State(
            state.positions.clone(),
            state.velocity.clone(),
            previous_velocity=prev_vel.clone(),
            history=state.history.clone(),
            candidate=cand.clone(),
            inertial=inert.clone(),
        )
        self.history_scale_shape = tuple(state.history.log_scale.shape)
        self.body_positions = joint_body.positions.clone()
        self.frame_body = joint_body.positions.clone()
        self.target_body = control.body_next.clone()
        self.control = replace(
            control,
            body_current=self.frame_body,
            body_next=self.target_body,
            pin_targets=None if control.pin_targets is None else control.pin_targets.clone(),
        )
        self.init_target = torch.empty_like(state.positions)
        self.current_combined = torch.empty((nv + nb, 3), dtype=state.positions.dtype, device=device)
        self.proposal_combined = torch.empty_like(self.current_combined)
        self.projected_combined = torch.empty_like(self.current_combined)
        self.previous_combined = (
            torch.empty_like(self.current_combined) if joint_body.config.pair_contact_stiffness else None
        )
        self.body_contact = joint_body.body_contact
        self.prev_faces = joint_body.prev_faces

        if joint_body.targets is not None:
            init_targets = joint_body.targets(self.body_positions).clone()
            solver.energy.targets = init_targets
            self.targets_buf = init_targets
        else:
            self.targets_buf = None

    def _init_contact_buffers(self, joint_body, state):
        solver, joint = joint_body.solver, joint_body.joint
        device = state.positions.device
        vt_res, ee_res = solver.config.graph_pair_reserve or (0, 0)
        all_src, cloth_src, cross_src = joint.snapshot.contacts, joint.cloth_snapshot.contacts, joint.cross_pairs

        self.all_pairs = _alloc_pairs(
            _pair_capacity(len(all_src.vertex_ids), min(max(joint.nf, 2048), 16384), vt_res),
            _pair_capacity(len(all_src.edge_a), min(max(joint.ne, 2048), 32768), ee_res),
            device,
        )
        self.cloth_pairs = _alloc_pairs(
            _pair_capacity(len(cloth_src.vertex_ids), min(max(joint.nf // 2, 1024), 8192), vt_res),
            _pair_capacity(len(cloth_src.edge_a), min(max(joint.ne // 2, 1024), 16384), ee_res),
            device,
        )
        self.cross_pairs = _alloc_pairs(
            _pair_capacity(len(cross_src.vertex_ids), 1024),
            _pair_capacity(len(cross_src.edge_a), 1024),
            device,
        )
        self.all_snapshot = ContactSnapshot(joint.snapshot.reference.clone(), self.all_pairs)

        self.status = torch.zeros(_STATUS_SIZE, dtype=torch.int32, device=device)
        self._host_counts = torch.empty(_CROSS_EE - _UPDATES + 1, dtype=torch.int32)
        self.all_counts_wp = from_torch(self.status[_ALL_VT:_ALL_EE + 1])
        self.cloth_counts_wp = from_torch(self.status[_CLOTH_VT:_CLOTH_EE + 1])
        self.cross_counts_wp = from_torch(self.status[_CROSS_VT:_CROSS_EE + 1])

        self.prepare_pending = torch.zeros(1, dtype=torch.int32, device=device)
        self.targets_dirty = torch.zeros(1, dtype=torch.int32, device=device)
        self.first_iter_cond = torch.zeros(1, dtype=torch.int32, device=device)
        self.condition = torch.zeros(1, dtype=torch.int32, device=device)
        self.finish_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.pre_refresh_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.safe = torch.ones(1, dtype=torch.int32, device=device)
        self.part_overflow = torch.zeros(1, dtype=torch.int32, device=device)
        self.raw_counts = torch.zeros(4, dtype=torch.int32, device=device)
        self._zero_summary = torch.zeros(4, dtype=torch.int64, device=device)
        self._empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        self._empty_i32_wp = from_torch(self._empty_i32)

        self.status_wp = from_torch(self.status)
        self.prepare_pending_wp = from_torch(self.prepare_pending)
        self.targets_dirty_wp = from_torch(self.targets_dirty)
        self.first_iter_cond_wp = from_torch(self.first_iter_cond)
        self.condition_wp = from_torch(self.condition)
        self.finish_flag_wp = from_torch(self.finish_flag)
        self.pre_refresh_wp = from_torch(self.pre_refresh_flag)
        self.safe_wp = from_torch(self.safe)
        self.part_overflow_wp = from_torch(self.part_overflow)
        self.raw_counts_wp = from_torch(self.raw_counts)

        source_query = joint.detector.captured_query
        self.query_source = source_query
        if source_query is not None:
            self.query = GridQuery(
                joint.detector,
                source_query.positions,
                source_query.radius,
                source_query.epsilon,
                source_query.capacities,
                capture=False,
            )
            raw_vt, raw_ee = joint.last_raw_counts
            raw_vt_cap = _pair_capacity(raw_vt, len(self.all_pairs.vertex_ids), vt_res)
            raw_ee_cap = _pair_capacity(raw_ee, len(self.all_pairs.edge_a), ee_res)
            self.raw_vt_v = torch.empty(raw_vt_cap, dtype=torch.int32, device=device)
            self.raw_vt_f = torch.empty(raw_vt_cap, dtype=torch.int32, device=device)
            self.raw_ee_a = torch.empty(raw_ee_cap, dtype=torch.int32, device=device)
            self.raw_ee_b = torch.empty(raw_ee_cap, dtype=torch.int32, device=device)
        else:
            self.query = None
            self.raw_vt_v = self.raw_vt_f = self.raw_ee_a = self.raw_ee_b = None

        self.large_query_source = joint.large_query if joint.has_large else None
        if joint.has_large and self.query is not None and joint.large_query is not None:
            lq = joint.large_query
            self.large_query = BipartiteQuery(
                self.query.positions,
                joint.nv,
                joint.cloth_edges_i32,
                joint.large_faces,
                joint.large_edges,
                lq.radius,
                lq.epsilon,
                capacities=lq.capacities,
            )
            l_vt, l_ee = joint.last_large_counts
            l_vt_cap = _pair_capacity(l_vt, 1024)
            l_ee_cap = _pair_capacity(l_ee, 1024)
            self.raw_l_vt_v = torch.empty(l_vt_cap, dtype=torch.int32, device=device)
            self.raw_l_vt_f = torch.empty(l_vt_cap, dtype=torch.int32, device=device)
            self.raw_l_ee_a = torch.empty(l_ee_cap, dtype=torch.int32, device=device)
            self.raw_l_ee_b = torch.empty(l_ee_cap, dtype=torch.int32, device=device)
        else:
            self.large_query = None
            self.raw_l_vt_v = self.raw_l_vt_f = self.raw_l_ee_a = self.raw_l_ee_b = None

        self.load_host_snapshot(joint)

    def _capture_graph(self, state, control):
        device = state.positions.device
        prev_faces_bak = self.prev_faces.clone()
        body_bak = self.body_positions.clone()
        self.sync_step_inputs(state, body_bak, control)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        warp_stream = stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False):
            self._warmup(state, body_bak, control)
        torch.cuda.current_stream(device).wait_stream(stream)

        self.prev_faces.copy_(prev_faces_bak)
        self.sync_step_inputs(state, body_bak, control)
        self.load_host_snapshot(self.joint)

        # Private pool keeps temporary allocations valid across conditional captures.
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (torch.cuda.graph(self.graph, stream=stream), torch.cuda.use_mem_pool(self.pool),
              wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)):
            wp.capture_begin(stream=warp_stream, external=True)
            try:
                self._capture_body(warp_stream)
            finally:
                wp.capture_end(stream=warp_stream)

        self.prev_faces.copy_(prev_faces_bak)
        self.sync_step_inputs(state, body_bak, control)
        self.load_host_snapshot(self.joint)

    def _warmup(self, state, body_bak, control):
        self.refit_body()
        self.update_targets()
        self.prepare()
        self.first_iteration()
        self.loop_iteration()
        if self.query is not None:
            self.projected_combined[:self.joint.nv].copy_(self.state.positions)
            self.projected_combined[self.joint.nv:].copy_(body_bak)
            self.refresh()
        self.finish_flag.zero_()
        self._launch_finish()
        self.sync_step_inputs(state, body_bak, control)

    def _capture_body(self, warp_stream):
        wp.capture_if(self.prepare_pending_wp, self.prepare, stream=warp_stream)
        self.refit_body()
        if self.targets_buf is not None:
            wp.capture_if(self.targets_dirty_wp, self.update_targets, stream=warp_stream)
        wp.capture_if(self.first_iter_cond_wp, self.first_iteration, stream=warp_stream)
        self.refit_body()
        if self.targets_buf is not None:
            wp.capture_if(self.targets_dirty_wp, self.update_targets, stream=warp_stream)
        wp.capture_while(self.condition_wp, self.loop_iteration, stream=warp_stream)
        self._launch_finish()

    def refit_body(self):
        body_query = self.solver.body_query
        if body_query is not None:
            body_query.refit(self.body_positions, merged=len(body_query.components) == 1)

    def update_targets(self):
        if self.targets_buf is not None:
            self.targets_buf.copy_(self.joint_body.targets(self.body_positions))
        self.targets_dirty.zero_()

    def _project_into(self, cloth, body, cloth_proposal, body_proposal, *, current_ready=False):
        joint, nv = self.joint, self.joint.nv
        if not current_ready:
            self.current_combined[:nv].copy_(cloth)
            self.current_combined[nv:].copy_(body)

        interval = joint.config.refresh_interval
        if interval is not None and self.query is not None:
            self._launcher.launch(
                _check_interval_refresh, 1, inputs=[self.status_wp, int(interval), self.pre_refresh_wp],
            )
            self.projected_combined.copy_(self.current_combined)
            wp.capture_if(self.pre_refresh_wp, self.refresh)

        self.proposal_combined[:nv].copy_(cloth_proposal)
        self.proposal_combined[nv:].copy_(body_proposal)
        result = joint.project_device(
            self.all_snapshot,
            self.proposal_combined,
            self.current_combined,
            body,
            body_proposal,
            pair_counts=self.all_counts_wp,
        )
        self.projected_combined.copy_(result.positions)
        return result.needs_refresh

    def prepare(self):
        solver, nv = self.solver, self.joint.nv
        if solver.prescribe_pins and solver.has_pins:
            self.state.positions[solver.pin_indices] = self.control.pin_targets
        self.frame_body.copy_(self.body_positions)
        if self.previous_combined is not None:
            self.previous_combined[:nv].copy_(self.state.positions)
            self.previous_combined[nv:].copy_(self.frame_body)

        solver.predict(self.state, self.control, inertial_out=self.state.inertial, target_out=self.init_target)
        proj_refresh = self._project_into(self.state.positions, self.frame_body, self.init_target, self.frame_body)
        self.state.candidate.copy_(self.projected_combined[:nv])
        self.body_positions.copy_(self.projected_combined[nv:])

        self._launcher.launch(_post_prepare, 1, inputs=[proj_refresh, int(self.query is not None), self.status_wp])
        if self.query is not None:
            wp.capture_if(from_torch(proj_refresh[:1]), self.refresh)
        self._launcher.launch(
            _finalize_prepare,
            1,
            inputs=[
                self.status_wp,
                self.prepare_pending_wp,
                self.targets_dirty_wp,
                self.first_iter_cond_wp,
                self.condition_wp,
            ],
        )

    def _run_iteration(self, *, is_loop: bool):
        solver, joint_body, joint = self.solver, self.joint_body, self.joint
        nv, nb = joint.nv, len(self.body_positions)

        if solver.body_query is not None:
            solver.body_query.query_into(
                self.state.candidate,
                self.body_positions,
                self.frame_body,
                self.body_contact,
                max_dist=joint_body.body_max_dist,
                cull_radius=joint_body.body_max_dist,
                prev_faces=self.prev_faces,
                refit=False,
            )

        candidate = self.state.candidate
        gradient = solver.energy.gradient(
            candidate,
            self.state.inertial,
            self.state.positions,
            self.body_contact,
            cloth_pairs=self.cloth_pairs,
            pair_counts=self.cloth_counts_wp,
        )
        has_pressure = joint_body.config.pair_contact_stiffness != 0.0
        if has_pressure:
            self.current_combined[:nv].copy_(candidate)
            self.current_combined[nv:].copy_(self.body_positions)
            cross_contact(
                joint,
                candidate,
                self.body_positions,
                joint_body.config.pair_contact_stiffness,
                gradient=True,
                previous=self.previous_combined,
                radius=joint_body.config.pair_contact_radius,
                friction=solver.model.material.friction,
                current=self.current_combined,
                out=gradient,
                pairs=self.cross_pairs,
                pair_counts=self.cross_counts_wp,
            )

        update, history = self.network(
            gradient=gradient[None],
            history=self.state.history,
            pinned=solver.model.pinned,
            graph=solver.graph,
        )
        proposal = solver.constrain(candidate + update[0], self.control)
        proj_refresh = self._project_into(
            candidate, self.body_positions, proposal, self.target_body, current_ready=has_pressure,
        )
        max_log_scale = 1.0e30 if solver.max_log_scale is None else solver.max_log_scale
        self._launcher.launch(
            _accept_joint,
            max(nv, nb),
            inputs=[
                (candidate, wp.vec3),
                (self.projected_combined, wp.vec3),
                (history.last_gradient.reshape(-1, 3), wp.vec3),
                (history.log_scale.reshape(-1, 3), wp.vec3),
                nv,
                nb,
                (self.state.candidate, wp.vec3),
                (self.body_positions, wp.vec3),
                (self.state.history.last_gradient.reshape(-1, 3), wp.vec3),
                (self.state.history.last_update.reshape(-1, 3), wp.vec3),
                (self.state.history.log_scale.reshape(-1, 3), wp.vec3),
                proj_refresh,
                int(self.query is not None),
                int(is_loop),
                self.status_wp,
                self.condition_wp,
                float(max_log_scale),
            ],
        )
        if self.query is not None:
            wp.capture_if(from_torch(proj_refresh[:1]), self.refresh)

    def first_iteration(self):
        self._run_iteration(is_loop=False)
        self._launcher.launch(
            _finalize_first_iter,
            1,
            inputs=[self.status_wp, self.first_iter_cond_wp, self.targets_dirty_wp, self.condition_wp],
        )

    def loop_iteration(self):
        self._run_iteration(is_loop=True)

    def _pack_slot(self, slot, sources, targets, *, canonicalize: bool | None = None):
        if not slot.counts.numel():
            return
        if canonicalize is None:
            canonicalize = not slot.is_vt
        pack[(triton.cdiv(slot.counts.numel(), 4),)](
            slot.kept, slot.targets, slot.offsets, sources, targets,
            slot.counts.numel(), slot.capacity, 4, 32, canonicalize, num_warps=4,
        )

    def refresh(self):
        self.query.positions.copy_(self.projected_combined)
        self.query.calculate()
        if self.large_query is not None:
            self.large_query.calculate(self.query.positions)
            large_sum = self.large_query.summary
            l_vt_cap, l_ee_cap = len(self.raw_l_vt_v), len(self.raw_l_ee_a)
            l_vt_row, l_ee_row = self.large_query.vt.capacity, self.large_query.ee.capacity
        else:
            large_sum = self._zero_summary
            l_vt_cap = l_ee_cap = l_vt_row = l_ee_row = 0
        wp.launch(
            _check_raw_capacity,
            1,
            inputs=[
                from_torch(self.query.summary),
                from_torch(large_sum),
                len(self.raw_vt_v),
                len(self.raw_ee_a),
                self.query.vt.capacity,
                self.query.ee.capacity,
                self.query.vt.limit is None,
                self.query.ee.limit is None,
                l_vt_cap,
                l_ee_cap,
                l_vt_row,
                l_ee_row,
                self.raw_counts_wp,
                self.part_overflow_wp,
                self.safe_wp,
                self.status_wp,
                self.condition_wp,
            ],
        )
        wp.capture_if(self.safe_wp, self._pack_and_partition)

    def _pack_and_partition(self):
        joint = self.joint
        self.all_snapshot.reference.copy_(self.projected_combined)
        self._pack_slot(self.query.vt, self.raw_vt_v, self.raw_vt_f)
        self._pack_slot(self.query.ee, self.raw_ee_a, self.raw_ee_b)

        max_threads = joint.dat.launcher.max_blocks * 256
        self_contact = int(joint.config.self_contact)
        vt_stride = min(len(self.raw_vt_v), max_threads) if max_threads else len(self.raw_vt_v)
        ee_stride = min(len(self.raw_ee_a), max_threads) if max_threads else len(self.raw_ee_a)
        face_map_wp = joint.small_face_map_wp if joint.has_large else self._empty_i32_wp
        edge_map_wp = joint.small_edge_map_wp if joint.has_large else self._empty_i32_wp

        self._launcher.launch(
            _partition_vt,
            vt_stride,
            inputs=[
                self.raw_vt_v,
                self.raw_vt_f,
                face_map_wp,
                joint.surface_vertices_wp,
                joint.nv,
                joint.nf,
                self_contact,
                self.raw_counts_wp,
                vt_stride,
                self.all_pairs.vertex_ids,
                self.all_pairs.face_ids,
                len(self.all_pairs.vertex_ids),
                self.all_counts_wp,
                self.cloth_pairs.vertex_ids,
                self.cloth_pairs.face_ids,
                len(self.cloth_pairs.vertex_ids),
                self.cloth_counts_wp,
                self.cross_pairs.vertex_ids,
                self.cross_pairs.face_ids,
                len(self.cross_pairs.vertex_ids),
                self.cross_counts_wp,
                self.part_overflow_wp,
            ],
        )
        self._launcher.launch(
            _partition_ee,
            ee_stride,
            inputs=[
                self.raw_ee_a,
                self.raw_ee_b,
                edge_map_wp,
                joint.ne,
                self_contact,
                self.raw_counts_wp,
                ee_stride,
                self.all_pairs.edge_a,
                self.all_pairs.edge_b,
                len(self.all_pairs.edge_a),
                self.all_counts_wp,
                self.cloth_pairs.edge_a,
                self.cloth_pairs.edge_b,
                len(self.cloth_pairs.edge_a),
                self.cloth_counts_wp,
                self.cross_pairs.edge_a,
                self.cross_pairs.edge_b,
                len(self.cross_pairs.edge_a),
                self.cross_counts_wp,
                self.part_overflow_wp,
            ],
        )
        if self.large_query is not None:
            self._pack_slot(self.large_query.vt, self.raw_l_vt_v, self.raw_l_vt_f, canonicalize=False)
            self._pack_slot(self.large_query.ee, self.raw_l_ee_a, self.raw_l_ee_b, canonicalize=False)
            l_vt_stride = min(len(self.raw_l_vt_v), max_threads) if max_threads else len(self.raw_l_vt_v)
            l_ee_stride = min(len(self.raw_l_ee_a), max_threads) if max_threads else len(self.raw_l_ee_a)
            self._launcher.launch(
                _append_large_vt,
                l_vt_stride,
                inputs=[
                    self.raw_l_vt_v,
                    self.raw_l_vt_f,
                    joint.large_face_map_wp,
                    self.raw_counts_wp,
                    l_vt_stride,
                    self.all_pairs.vertex_ids,
                    self.all_pairs.face_ids,
                    len(self.all_pairs.vertex_ids),
                    self.all_counts_wp,
                    self.part_overflow_wp,
                ],
            )
            self._launcher.launch(
                _append_large_ee,
                l_ee_stride,
                inputs=[
                    self.raw_l_ee_a,
                    self.raw_l_ee_b,
                    joint.large_edge_map_wp,
                    self.raw_counts_wp,
                    l_ee_stride,
                    self.all_pairs.edge_a,
                    self.all_pairs.edge_b,
                    len(self.all_pairs.edge_a),
                    self.all_counts_wp,
                    self.cross_pairs.edge_a,
                    self.cross_pairs.edge_b,
                    len(self.cross_pairs.edge_a),
                    self.cross_counts_wp,
                    self.part_overflow_wp,
                ],
            )
        self._launcher.launch(
            _finish_partition,
            1,
            inputs=[
                self.part_overflow_wp,
                len(self.all_pairs.vertex_ids),
                len(self.all_pairs.edge_a),
                len(self.cloth_pairs.vertex_ids),
                len(self.cloth_pairs.edge_a),
                len(self.cross_pairs.vertex_ids),
                len(self.cross_pairs.edge_a),
                self.status_wp,
                self.condition_wp,
            ],
        )

    def _launch_finish(self):
        state = self.state
        self._launcher.launch(
            _maybe_finish_joint,
            len(state.positions),
            inputs=[
                (state.candidate, wp.vec3),
                (state.positions, wp.vec3),
                (state.velocity, wp.vec3),
                (state.previous_velocity, wp.vec3),
                self.status_wp,
                self.finish_flag_wp,
                float(self.solver.model.config.dt),
                int(self.solver.config.iterations),
            ],
        )

    def fits_host(self, joint, state) -> bool:
        if tuple(state.history.log_scale.shape) != self.history_scale_shape:
            return False
        if self.network is not self.solver.inference_network():
            return False
        if self.query is not None:
            if self.query_source is not joint.detector.captured_query:
                return False
            raw_vt, raw_ee = joint.last_raw_counts
            if raw_vt > len(self.raw_vt_v) or raw_ee > len(self.raw_ee_a):
                return False
        if joint.has_large:
            if self.large_query is None or self.large_query_source is not joint.large_query:
                return False
            l_vt, l_ee = joint.last_large_counts
            if l_vt > len(self.raw_l_vt_v) or l_ee > len(self.raw_l_ee_a):
                return False
        for src, dst in (
            (joint.snapshot.contacts, self.all_pairs),
            (joint.cloth_snapshot.contacts, self.cloth_pairs),
            (joint.cross_pairs, self.cross_pairs),
        ):
            if any(s.numel() > d.numel() for s, d in zip(src.tensors(), dst.tensors())):
                return False
        return True

    def load_host_snapshot(self, joint):
        self.all_snapshot.reference.copy_(joint.snapshot.reference)
        for src, dst in (
            (joint.snapshot.contacts, self.all_pairs),
            (joint.cloth_snapshot.contacts, self.cloth_pairs),
            (joint.cross_pairs, self.cross_pairs),
        ):
            for d, s in zip(dst.tensors(), src.tensors()):
                if len(s):
                    d[:len(s)].copy_(s)
        self._host_counts[0] = joint.updates
        self._host_counts[1] = 0
        self._host_counts[2] = 0
        self._host_counts[3] = len(joint.snapshot.contacts.vertex_ids)
        self._host_counts[4] = len(joint.snapshot.contacts.edge_a)
        self._host_counts[5] = len(joint.cloth_snapshot.contacts.vertex_ids)
        self._host_counts[6] = len(joint.cloth_snapshot.contacts.edge_a)
        self._host_counts[7] = len(joint.cross_pairs.vertex_ids)
        self._host_counts[8] = len(joint.cross_pairs.edge_a)
        self.status[_UPDATES:_CROSS_EE + 1].copy_(self._host_counts)
        self.snapshot_updated_in_graph = False

    def sync_step_inputs(self, state, body_positions, control):
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        targets = [
            self.state.positions,
            self.state.velocity,
            self.state.previous_velocity,
            self.state.history.last_gradient,
            self.state.history.last_update,
            self.state.history.log_scale,
            self.body_positions,
            self.target_body,
        ]
        sources = [
            state.positions,
            state.velocity,
            prev_vel,
            state.history.last_gradient,
            state.history.last_update,
            state.history.log_scale,
            body_positions,
            control.body_next,
        ]
        if control.pin_targets is not None and control.pin_targets.numel():
            targets.append(self.control.pin_targets)
            sources.append(control.pin_targets)
        torch._foreach_copy_(targets, sources)

    def _sync_detector_buffers(self):
        if self.query is not None and self.last_status[_UPDATED]:
            self.joint.detector.buffers["vt"] = (self.query.vt.targets, self.query.vt.counts)
            self.joint.detector.buffers["ee"] = (self.query.ee.targets, self.query.ee.counts)

    def begin_step(self, *, do_finish: bool):
        stream = stream_from_torch(torch.cuda.current_stream(self.state.positions.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _begin_step_status,
                1,
                inputs=[
                    self.status_wp,
                    self.prepare_pending_wp,
                    self.targets_dirty_wp,
                    self.first_iter_cond_wp,
                    self.condition_wp,
                    self.finish_flag_wp,
                    int(self.solver.config.iterations),
                    int(do_finish),
                ],
            )
        self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()

    def resume_step(self, *, do_finish: bool):
        stream = stream_from_torch(torch.cuda.current_stream(self.state.positions.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _resume_step_status,
                1,
                inputs=[
                    self.status_wp,
                    self.prepare_pending_wp,
                    self.targets_dirty_wp,
                    self.first_iter_cond_wp,
                    self.condition_wp,
                    self.finish_flag_wp,
                    int(self.solver.config.iterations),
                    int(do_finish),
                ],
            )
        self.graph.replay()
        self.last_status = self.status.tolist()
        self._sync_detector_buffers()

    def needs_host_action(self) -> bool:
        return bool(
            self.last_status[_REFRESH]
            or self.last_status[_BODY_DIRTY]
            or self.last_status[ITER_INDEX] < self.solver.config.iterations
        )

    def needs_host_detect(self) -> bool:
        return bool(self.last_status[_REFRESH])

    def consume_in_graph_detections(self) -> int:
        count = int(self.last_status[_DETECTIONS])
        self.last_status[_DETECTIONS] = 0
        if count:
            self.snapshot_updated_in_graph = True
        return count

    def current_iteration(self) -> int:
        return int(self.last_status[ITER_INDEX])

    def current_updates(self) -> int:
        return int(self.last_status[_UPDATES])

    def export_mid_step(self) -> dict:
        return {
            "iteration": self.current_iteration(),
            "body_dirty": int(self.last_status[_BODY_DIRTY]),
            "positions": self.state.positions.clone(),
            "velocity": self.state.velocity.clone(),
            "previous_velocity": self.state.previous_velocity.clone(),
            "history": self.state.history.clone(),
            "candidate": self.state.candidate.clone(),
            "inertial": self.state.inertial.clone(),
            "body_positions": self.body_positions.clone(),
            "frame_body": self.frame_body.clone(),
            "target_body": self.target_body.clone(),
            "previous_combined": None if self.previous_combined is None else self.previous_combined.clone(),
        }

    def import_mid_step(self, saved: dict, joint):
        torch._foreach_copy_(
            [
                self.state.positions,
                self.state.velocity,
                self.state.previous_velocity,
                self.state.history.last_gradient,
                self.state.history.last_update,
                self.state.history.log_scale,
                self.state.candidate,
                self.state.inertial,
                self.body_positions,
                self.frame_body,
                self.target_body,
            ],
            [
                saved["positions"],
                saved["velocity"],
                saved["previous_velocity"],
                saved["history"].last_gradient,
                saved["history"].last_update,
                saved["history"].log_scale,
                saved["candidate"],
                saved["inertial"],
                saved["body_positions"],
                saved["frame_body"],
                saved["target_body"],
            ],
        )
        if self.previous_combined is not None and saved["previous_combined"] is not None:
            self.previous_combined.copy_(saved["previous_combined"])
        self.update_targets()
        self.load_host_snapshot(joint)
        self.status[ITER_INDEX].fill_(saved["iteration"])
        self.status[_BODY_DIRTY].fill_(saved["body_dirty"])
        self.last_status[ITER_INDEX] = saved["iteration"]
        self.last_status[_BODY_DIRTY] = saved["body_dirty"]

    def active_cloth_pairs(self) -> ContactPairs:
        vt, ee = self.last_status[_CLOTH_VT], self.last_status[_CLOTH_EE]
        return ContactPairs(
            self.cloth_pairs.vertex_ids[:vt],
            self.cloth_pairs.face_ids[:vt],
            self.cloth_pairs.edge_a[:ee],
            self.cloth_pairs.edge_b[:ee],
        )

    def active_cross_pairs(self) -> ContactPairs:
        vt, ee = self.last_status[_CROSS_VT], self.last_status[_CROSS_EE]
        return ContactPairs(
            self.cross_pairs.vertex_ids[:vt],
            self.cross_pairs.face_ids[:vt],
            self.cross_pairs.edge_a[:ee],
            self.cross_pairs.edge_b[:ee],
        )
