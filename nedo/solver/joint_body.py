import torch

from ..collision.joint import BodyDAT
from ..energy import cross_contact, scalar_terms
from ..state import ContactPairs, ContactSnapshot, History


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    def __init__(self, solver, body, body_faces, config, targets=None):
        self.solver = solver
        self.config = config
        self.positions = body.clone()
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        self.body_contact = solver.body_query.allocate_planes(num_verts, body.device)
        num_components = len(solver.body_query.components)
        if num_components == 1:
            prev_face_shape = (num_verts,)
        else:
            prev_face_shape = (num_verts, num_components)
        self.prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=body.device)
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        self.iteration_graph = None
        self.metrics = {}

    def _contact(self, state, frame_body, *, refit=True):
        self.solver.body_query.query_into(
            state.candidate,
            self.positions,
            frame_body,
            self.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=self.prev_faces,
            refit=refit,
        )
        state.body_contact = self.body_contact
        if self.targets is not None and (refit or self.solver.energy.targets is None):
            targets = self.targets(self.positions)
            current_targets = self.solver.energy.targets
            if current_targets is None or current_targets.shape != targets.shape:
                self.solver.energy.targets = targets.clone()
            else:
                current_targets.copy_(targets)

    def _pressure(self, cloth, previous, *, gradient, current=None, out=None):
        config = self.config
        return cross_contact(
            self.joint,
            cloth,
            self.positions,
            config.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=config.pair_contact_radius,
            friction=self.solver.model.material.friction,
            current=current,
            out=out,
        )

    def _can_use_graph(self, state) -> bool:
        return (
            self.solver.config.cuda_graph
            and not self.solver.network.training
            and state.positions.is_cuda
        )

    def _ensure_graph(self, state, control):
        from .joint_graph import JointGraph

        if self.joint.snapshot is None:
            self.joint.detect(self.joint.pack(state.positions, self.positions))
        body_query = self.solver.body_query
        if body_query is not None and body_query.points is None:
            merged = len(body_query.components) == 1
            body_query.refit(self.positions, merged=merged)
            body_query.refit(self.positions, merged=merged)

        graph = self.iteration_graph
        if graph is None or not graph.fits_host(self.joint, state):
            if graph is not None and graph.snapshot_updated_in_graph:
                self.joint.detect(self.joint.pack(state.positions, self.positions))
            graph = JointGraph(self, state, control)
            self.iteration_graph = graph
        return graph

    def _finalize_graph(self, graph, state, target, detections_before, *, compute_energy: bool):
        solver = self.solver
        self.positions.copy_(graph.body_positions)
        self.metrics = {}
        if not compute_energy:
            state.positions = graph.state.positions.clone()
            torch._foreach_copy_(
                [
                    state.velocity,
                    state.previous_velocity,
                    state.history.last_gradient,
                    state.history.last_update,
                    state.history.log_scale,
                ],
                [
                    graph.state.velocity,
                    graph.state.previous_velocity,
                    graph.state.history.last_gradient,
                    graph.state.history.last_update,
                    graph.state.history.log_scale,
                ],
            )
            state.candidate = None
            state.inertial = None
            state.collision_snapshot = None
            state.body_contact = None
            state.iteration = 0
            state.frame += 1
            return {}

        frame_body = graph.frame_body
        state.positions = graph.state.positions.clone()
        state.velocity = graph.state.velocity.clone()
        state.previous_velocity = graph.state.previous_velocity.clone()
        state.candidate = graph.state.candidate.clone()
        state.inertial = graph.state.inertial.clone()
        state.history = graph.state.history.clone()
        state.iteration = graph.current_iteration()

        cloth_pairs = graph.active_cloth_pairs()
        self.joint.cross_pairs = graph.active_cross_pairs()
        self.joint.cloth_snapshot = ContactSnapshot(
            graph.all_snapshot.reference[:self.joint.nv].clone(),
            ContactPairs(*(t.clone() for t in cloth_pairs.tensors())),
        )
        state.collision_snapshot = self.joint.cloth_snapshot
        self._contact(state, frame_body, refit=True)
        error = (self.positions - target).norm(dim=-1)
        self.metrics = {
            "iterations": state.iteration,
            "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
            "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
            "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
            "body_target_max_mm": float(error.max() * 1000),
            "joint_detections": self.joint.detections - detections_before,
        }
        _, terms = solver.energy.evaluate(
            state.candidate, state.inertial, state.positions,
            state.body_contact, cloth_pairs=cloth_pairs,
        )
        if self.config.pair_contact_stiffness:
            terms["pair_contact"] = self._pressure(
                state.candidate, graph.previous_combined, gradient=False,
            )
        solver.finish(state)
        return scalar_terms(terms)

    @torch.no_grad()
    def _step_graph(self, state, control, *, compute_energy: bool):
        detections_before = self.joint.detections
        graph = self._ensure_graph(state, control)
        graph.sync_step_inputs(state, self.positions, control)
        graph.begin_step(do_finish=not compute_energy)
        self.joint.detections += graph.consume_in_graph_detections()

        while graph.needs_host_action():
            if graph.needs_host_detect():
                self.joint.detect(self.joint.pack(graph.state.candidate, graph.body_positions))
                if not graph.fits_host(self.joint, state):
                    from .joint_graph import JointGraph

                    saved = graph.export_mid_step()
                    graph = JointGraph(self, state, control)
                    self.iteration_graph = graph
                    graph.import_mid_step(saved, self.joint)
                else:
                    graph.load_host_snapshot(self.joint)
            graph.resume_step(do_finish=not compute_energy)
            self.joint.detections += graph.consume_in_graph_detections()

        self.joint.updates = graph.current_updates()
        return self._finalize_graph(
            graph, state, control.body_next, detections_before, compute_energy=compute_energy,
        )

    @torch.no_grad()
    def step_many(self, state, controls, *, compute_last_energy=False):
        terms = {}
        for index, control in enumerate(controls, 1):
            terms = self.step(
                state, control, compute_energy=compute_last_energy and index == len(controls),
            )
        return terms

    @torch.no_grad()
    def step(self, state, control, *, compute_energy=True):
        solver = self.solver
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])
        if self._can_use_graph(state):
            solver.inference_network()
            return self._step_graph(state, control, compute_energy=compute_energy)
        if self.iteration_graph is not None and self.iteration_graph.snapshot_updated_in_graph:
            self.joint.snapshot = None
            self.iteration_graph.snapshot_updated_in_graph = False

        if solver.prescribe_pins and solver.has_pins:
            state.positions = solver.constrain(state.positions, control)
        frame_body = self.positions.clone()
        target = control.body_next
        detections = self.joint.detections
        if self.config.pair_contact_stiffness:
            previous = torch.cat((state.positions, frame_body))
        else:
            previous = None

        state.inertial, init_target = solver.predict(state, control)
        state.candidate, self.positions = self.joint.project(state.positions, frame_body, init_target, frame_body)
        state.collision_snapshot = self.joint.cloth_snapshot
        state.iteration = 0

        network = solver.network if solver.network.training else solver.inference_network()
        body_dirty = True
        for _ in range(solver.config.iterations):
            self._contact(state, frame_body, refit=body_dirty)
            inputs = solver.network_inputs(state, state.candidate)
            candidate = state.candidate
            combined = None
            if self.config.pair_contact_stiffness:
                combined = self.joint.pack(candidate, self.positions)
                self._pressure(candidate, previous, gradient=True, current=combined, out=inputs["gradient"][0])
            update, history = network(**inputs)
            proposal = solver.constrain(candidate + update[0], control)
            state.candidate, self.positions = self.joint.project(
                candidate, self.positions, proposal, target, current=combined,
            )
            body_dirty = self.joint.last_body_moved
            state.collision_snapshot = self.joint.cloth_snapshot
            state.history = History(
                history.last_gradient,
                (state.candidate - candidate)[None],
                solver.clamp_log_scale(history.log_scale),
            )
            state.iteration += 1

        self.metrics = {}
        terms = {}
        if compute_energy:
            self._contact(state, frame_body, refit=body_dirty)
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": self.joint.detections - detections,
            }
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                terms["pair_contact"] = self._pressure(state.candidate, previous, gradient=False)
        solver.finish(state)
        return scalar_terms(terms) if compute_energy else {}
