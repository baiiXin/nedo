from dataclasses import dataclass, replace

import torch
import warp as wp

from ..state import ContactPairs, ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .dat import DAT
from .hash import BipartiteQuery, Detector, _next_capacity
from .topology import contact_filter_keys, mesh_topology

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _update_unused_and_moved(
    positions: wp.array[wp.vec3],
    body: wp.array[wp.vec3],
    body_proposal: wp.array[wp.vec3],
    body_surface: wp.array[wp.bool],
    nv: int,
    refresh: wp.array[wp.int32],
):
    j = wp.tid()
    pos = positions[nv + j]
    if not body_surface[j]:
        pos = body_proposal[j]
        positions[nv + j] = pos
    old = body[j]
    if pos[0] != old[0] or pos[1] != old[1] or pos[2] != old[2]:
        wp.atomic_max(refresh, 1, 1)


@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None


@dataclass(frozen=True)
class _JointMesh:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    config: object
    faces_i32: torch.Tensor | None = None
    edges_i32: torch.Tensor | None = None
    vertex_triangle_filter: torch.Tensor | None = None
    edge_edge_filter: torch.Tensor | None = None


def _primitive_extents(positions, primitives):
    pts = positions[primitives]
    return (pts.max(1).values - pts.min(1).values).max(1).values


def _remap_keys(keys, old_cols, new_cols, row_offset=0, col_offset=0):
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


class BodyDAT:
    def __init__(self, cloth, body, body_faces, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.config = config
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        self.has_unused_vertices = not bool(self.body_surface.all())
        self.surface_vertices = torch.cat((torch.ones(self.nv, dtype=torch.bool, device=body.device),
                                           self.body_surface))

        body_edges, _, _ = mesh_topology(body_faces)
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        rest = torch.cat((cloth.rest, body))
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=faces.int().contiguous(),
            edges_i32=edges.int().contiguous(),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        det_model = self._build_detector_mesh(cloth, body, body_faces, body_edges, solver_config.filter_rings)
        self.detector = Detector(det_model, self.solver_config)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.faces_wp = from_torch(self.model.faces_i32)
        self.edges_wp = from_torch(self.model.edges_i32)
        self.body_surface_wp = from_torch(self.body_surface)
        self.surface_vertices_wp = from_torch(self.surface_vertices)
        self.launcher = KernelLauncher()
        self.pressure_launcher = KernelLauncher()
        self._current_buf = torch.empty_like(rest)
        self._proposal_buf = torch.empty_like(rest)
        self.snapshot = None
        self.cloth_snapshot = None
        self.cross_pairs = None
        self.large_query = None
        self.last_raw_counts = (0, 0)
        self.last_large_counts = (0, 0)
        self.updates = 0
        self.detections = 0

    def _build_detector_mesh(self, cloth, body, body_faces, body_edges, filter_rings):
        # Keep oversized collider primitives (e.g. ground planes) out of the fine spatial hash grid.
        cloth_ext = float(_primitive_extents(cloth.rest, cloth.faces).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        if not self.config.self_contact:
            if len(body_faces):
                bf_large = _primitive_extents(body, body_faces) > large_thresh
            if len(body_edges):
                be_large = _primitive_extents(body, body_edges) > large_thresh
        self.has_large = bf_large is not None and bool(bf_large.any() or be_large.any())

        if self.has_large:
            small_bf_ids = (~bf_large).nonzero().flatten()
            large_bf_ids = bf_large.nonzero().flatten()
            small_be_ids = (~be_large).nonzero().flatten()
            large_be_ids = be_large.nonzero().flatten()
            small_faces = torch.cat((cloth.faces, body_faces[small_bf_ids] + self.nv))
            small_edges = torch.cat((cloth.edges, body_edges[small_be_ids] + self.nv))
            self.small_face_map = torch.cat((
                torch.arange(self.nf, dtype=torch.int32, device=body.device),
                (small_bf_ids + self.nf).to(torch.int32),
            ))
            self.small_edge_map = torch.cat((
                torch.arange(self.ne, dtype=torch.int32, device=body.device),
                (small_be_ids + self.ne).to(torch.int32),
            ))
            self.large_faces = (body_faces[large_bf_ids] + self.nv).int().contiguous()
            self.large_edges = (body_edges[large_be_ids] + self.nv).int().contiguous()
            self.large_face_map = (large_bf_ids + self.nf).to(torch.int32)
            self.large_edge_map = (large_be_ids + self.ne).to(torch.int32)
            self.cloth_edges_i32 = cloth.edges.int().contiguous()
            self.small_face_map_wp = from_torch(self.small_face_map)
            self.small_edge_map_wp = from_torch(self.small_edge_map)
            self.large_face_map_wp = from_torch(self.large_face_map)
            self.large_edge_map_wp = from_torch(self.large_edge_map)
            vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(small_faces)).sort().values
            ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(small_edges)).sort().values
            return _JointMesh(
                rest=self.model.rest,
                faces=small_faces,
                edges=small_edges,
                config=cloth.config,
                vertex_triangle_filter=vt,
                edge_edge_filter=ee,
            )

        body_vt, body_ee = contact_filter_keys(body_faces, body_edges, len(body), filter_rings)
        vt = torch.cat((
            _remap_keys(cloth.vertex_triangle_filter, self.nf, len(self.model.faces)),
            _remap_keys(body_vt, len(body_faces), len(self.model.faces), row_offset=self.nv, col_offset=self.nf),
        )).sort().values
        ee = torch.cat((
            _remap_keys(cloth.edge_edge_filter, self.ne, len(self.model.edges)),
            _remap_keys(body_ee, len(body_edges), len(self.model.edges), row_offset=self.ne, col_offset=self.ne),
        )).sort().values
        return replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

    def pack(self, cloth: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return torch.cat((cloth, body), out=self._current_buf)

    @torch.no_grad()
    def detect(self, positions):
        reference = positions.clone()
        pairs = self.detector.detect(reference, self.dat.query_radius, capture=positions.is_cuda)
        self.last_raw_counts = (len(pairs.vertex_ids), len(pairs.edge_a))
        keep_vt = self.surface_vertices[pairs.vertex_ids]
        if self.config.self_contact:
            keep_ee = torch.ones_like(pairs.edge_a, dtype=torch.bool)
        else:
            keep_vt &= (pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf)
            keep_ee = (pairs.edge_a < self.ne) | (pairs.edge_b < self.ne)
        pairs = pairs.select(keep_vt, keep_ee)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b
        if self.has_large:
            vt_f = self.small_face_map[vt_f]
            ee_a = self.small_edge_map[ee_a]
            ee_b = self.small_edge_map[ee_b]
            if self.large_query is None:
                self.large_query = BipartiteQuery(
                    reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                    self.dat.query_radius, self.solver_config.edge_eps,
                )
            summary = self.large_query.calculate(reference).tolist()
            caps = (_next_capacity(self.large_query.vt, summary[1]), _next_capacity(self.large_query.ee, summary[3]))
            if caps != self.large_query.capacities:
                self.large_query = BipartiteQuery(
                    reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                    self.dat.query_radius, self.solver_config.edge_eps, capacities=caps,
                )
                summary = self.large_query.calculate(reference).tolist()
            lv, lf, lea, leb = self.large_query.pairs(summary)
            self.last_large_counts = (len(lv), len(lea))
            if lv.numel():
                vt_v = torch.cat((vt_v, lv))
                vt_f = torch.cat((vt_f, self.large_face_map[lf]))
            if lea.numel():
                ee_a = torch.cat((ee_a, lea))
                ee_b = torch.cat((ee_b, self.large_edge_map[leb]))

        pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        self.snapshot = ContactSnapshot(reference, pairs)

        cloth_vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf)
        cloth_ee = (pairs.edge_a < self.ne) & (pairs.edge_b < self.ne)
        self.cloth_snapshot = ContactSnapshot(reference[:self.nv], pairs.select(cloth_vt, cloth_ee))

        # Cloth vertices already get nearest-body forces; keep body-vertex/cloth-face and cross EE pairs.
        cross_vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf)
        cross_ee = (pairs.edge_a < self.ne) & (pairs.edge_b >= self.ne)
        self.cross_pairs = pairs.select(cross_vt, cross_ee)
        self.updates = 0
        self.detections += 1

    @torch.no_grad()
    def project_device(self, snapshot, proposal, current, body, body_proposal, *, pair_counts=None):
        track_from = len(current) if self.has_unused_vertices else self.nv
        result = self.dat.project(snapshot, proposal, current, pair_counts=pair_counts, track_moved_from=track_from)
        if self.has_unused_vertices:
            with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(
                    _update_unused_and_moved,
                    len(body),
                    inputs=[
                        (result.positions, wp.vec3),
                        (body, wp.vec3),
                        (body_proposal, wp.vec3),
                        self.body_surface_wp,
                        self.nv,
                        result.needs_refresh,
                    ],
                )
        return result

    @torch.no_grad()
    def project(self, cloth, body, cloth_proposal, body_proposal, *, current=None):
        if current is None:
            current = torch.cat((cloth, body), out=self._current_buf)
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)
        proposal = torch.cat((cloth_proposal, body_proposal), out=self._proposal_buf)
        result = self.project_device(self.snapshot, proposal, current, body, body_proposal)
        positions = result.positions
        self.updates += 1
        refresh, moved = result.needs_refresh.tolist()
        if refresh:
            self.detect(positions)
        self.last_body_moved = bool(moved)
        return positions[:self.nv], positions[self.nv:]
