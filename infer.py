"""Run inference on a scene specified by a YAML file."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from examples.scenes import generated_scene
from nedo.collision.joint import JointBodyConfig
from nedo.collision.topology import morton_mesh_permutation
from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config, resolve_device
from nedo.energy import StitchEnergy
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.scene import Scene
from nedo.solver.joint_body import JointBody
from nedo.solver.solver import Solver
from nedo.state import Control, State


def reorder_scene(scene: Scene):
    """Morton-order vertices and elements for better GPU cache locality."""
    # Preserve original vertex ordering for pinned scenes so pins_at() indices stay aligned.
    if scene.pin_mask is not None and bool(scene.pin_mask.any()):
        return None, None
    elements = scene.tets if scene.tets is not None else scene.faces
    perm, inv_perm, elem_order = morton_mesh_permutation(scene.rest, elements)
    scene.rest = scene.rest[perm].contiguous()
    scene.positions = scene.positions[perm].contiguous()
    scene.velocity = scene.velocity[perm].contiguous()
    scene.components = scene.components[perm.cpu().numpy()]
    if scene.tets is not None:
        scene.tets = inv_perm[scene.tets][elem_order].contiguous()
        if scene.tet_density is not None:
            scene.tet_density = scene.tet_density[elem_order].contiguous()
        if scene.tet_stiffness_scale is not None:
            scene.tet_stiffness_scale = scene.tet_stiffness_scale[elem_order].contiguous()
        if scene.tet_components is not None:
            scene.tet_components = scene.tet_components[elem_order.cpu().numpy()]
        if scene.skin_tets is not None:
            scene.skin_tets = inv_perm[scene.skin_tets].contiguous()
    else:
        scene.faces = inv_perm[scene.faces][elem_order].contiguous()
    if scene.stitch_indices.numel():
        scene.stitch_indices = inv_perm[scene.stitch_indices].contiguous()
    if scene.attachment_ids.numel():
        scene.attachment_ids = inv_perm[scene.attachment_ids].contiguous()
    return perm, inv_perm


def with_scene_constraints(energy, scene: Scene, plan: dict):
    attachment_stiffness = plan.get("attachment_stiffness", 0.0)
    ids = scene.attachment_ids if attachment_stiffness else scene.attachment_ids[:0]
    if not (scene.stitch_indices.numel() or ids.numel()):
        return energy
    stiffness = plan["stitch_stiffness"] if scene.stitch_indices.numel() else 0.0
    return StitchEnergy(
        energy, scene.stitch_indices, scene.stitch_ratios, stiffness, ids, attachment_stiffness,
    )


def hold_final_pose(scene: Scene, seconds: float):
    if scene.bodies is None:
        raise ValueError("hold_seconds is only supported for recorded body trajectories")
    scene.bodies = torch.cat((scene.bodies, scene.bodies[-1:]))
    scene.times = np.append(scene.times, scene.times[-1] + seconds)


def load_plan_and_scene(path: Path, device: torch.device):
    plan = yaml.safe_load(path.read_text()) or {}
    config = load_config(path.parent / plan["base_config"])
    config = replace(
        config,
        physics=replace(config.physics, **(plan.get("physics") or {})),
        solver=replace(config.solver, **(plan.get("solver") or {})),
    )
    if "scene" in plan:
        scene = generated_scene(plan, path.parent, config.physics.dt, device)
    else:
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve(), device)
    if scene.tets is None:
        config = replace(config, material=replace(config.material, **(plan.get("material") or {})))
    if plan.get("hold_seconds", 0.0):
        hold_final_pose(scene, plan["hold_seconds"])
    return plan, config, scene


@torch.no_grad()
def compute_metrics(state, model, solver, joint_body, body, terms, dt, elapsed):
    ratio = model.edge_ratios(state.positions)
    row = {
        "step": state.frame,
        "time": state.frame * dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    if solver.body_query is not None:
        contact = solver.body_query.query(state.positions, body)
        gap = ((state.positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    if joint_body is not None:
        row.update(joint_body.metrics)
    detector = joint_body.joint.detector if joint_body is not None else solver.detector
    for kind, capacity in [("vt", detector.config.vt_buffer_size), ("ee", detector.config.ee_buffer_size)]:
        if kind in detector.buffers:
            counts = detector.buffers[kind][1]
            row[f"{kind}_max_candidates"] = int(counts.max())
            if capacity is None:
                dropped = 0
            else:
                dropped = int((counts - capacity).clamp_min(0).sum())
            row[f"{kind}_dropped_last_query"] = dropped
    return row


class RolloutRecorder:
    """Record rollout frames into pinned host memory asynchronously without GPU-CPU stalls."""

    def __init__(self, max_frames, cloth_shape, body_shape, inv_perm=None, skin=None):
        self.inv_perm = None if inv_perm is None else inv_perm.cpu()
        self.skin = None if skin is None else (skin[0].cpu(), skin[1].cpu())
        self.positions = torch.empty((max_frames, *cloth_shape), dtype=torch.float32, pin_memory=True)
        self.bodies = torch.empty((max_frames, *body_shape), dtype=torch.float32, pin_memory=True)
        self.saved_steps: list[int] = []

    def record(self, frame: int, cloth: torch.Tensor, body: torch.Tensor):
        idx = len(self.saved_steps)
        self.positions[idx].copy_(cloth, non_blocking=True)
        if body.numel():
            self.bodies[idx].copy_(body, non_blocking=True)
        self.saved_steps.append(frame)

    def save(self, out: Path, *, faces, body_faces, components, face_components=None, dt, save_stride, result):
        torch.cuda.synchronize()
        count = len(self.saved_steps)
        saved_cloth = self.positions[:count]
        if self.skin is not None:
            skin_tets, skin_weights = self.skin
            saved_cloth = (saved_cloth[:, skin_tets] * skin_weights[None, ..., None]).sum(2)
        elif self.inv_perm is not None:
            saved_cloth = saved_cloth[:, self.inv_perm]
        payload = {
            "positions": saved_cloth.numpy(),
            "body_positions": self.bodies[:count].numpy(),
            "faces": faces.cpu().numpy(),
            "body_faces": body_faces.cpu().numpy(),
            "component_id": components,
            "saved_steps": np.array(self.saved_steps),
            "times": np.array(self.saved_steps) * dt,
            "dt": dt * save_stride,
            "metadata_json": json.dumps(result),
        }
        if face_components is not None:
            payload["face_component_id"] = face_components
        np.savez(out / "rollout.npz", **payload)
        (out / "result.json").write_text(json.dumps(result, indent=2))


def run_rollout(config_path: Path, checkpoint_path: Path, output_dir: Path):
    path = config_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    device = resolve_device()
    plan, config, scene = load_plan_and_scene(path, device)

    weights = inference_weights(load_checkpoint(checkpoint_path))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    orig_faces = scene.faces
    orig_components = scene.components
    perm, inv_perm = reorder_scene(scene)
    if plan.get("exclude_hand_contact"):
        if scene.body_faces_without_hands is None:
            raise ValueError("exclude_hand_contact requires body_triangles_without_hands in body.npz")
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces

    skin = None
    face_components = None
    if scene.tets is not None:
        tet_material = TetMaterial(**(plan.get("material") or {}))
        model = TetModelBuilder(
            scene.rest,
            scene.tets,
            pinned=scene.pin_mask,
            tet_density=scene.tet_density,
            tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings)
        if scene.skin_tets is not None:
            skin = (scene.skin_tets, scene.skin_weights)
            orig_faces = scene.skin_faces
            orig_components = np.zeros(len(scene.skin_tets), dtype=np.int64)
        else:
            orig_faces = perm[model.faces] if perm is not None else model.faces
            if scene.tet_components is not None:
                face_components = scene.tet_components[model.face_tet_ids.cpu().numpy()]
    else:
        model = ModelBuilder(
            scene.rest,
            scene.faces,
            pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios),
        ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)
    solver = Solver(
        model,
        network,
        collision_faces,
        config=config.solver,
        prescribe_pins=scene.prescribe_before_step,
    )
    solver.energy = with_scene_constraints(solver.energy, scene, plan)

    has_attachments = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
    previous_body = scene.body_at(0)
    joint_body = None
    if "body_motion" in plan:
        joint_body = JointBody(
            solver,
            previous_body,
            collision_faces,
            JointBodyConfig(**plan["body_motion"]),
            scene.targets if has_attachments else None,
        )

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(path.read_text())

    started = time.monotonic()
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    save_stride = plan["save_stride"]
    check_stride = plan["check_stride"]
    steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    max_frames = 1 + (steps + save_stride - 1) // save_stride
    recorder = RolloutRecorder(
        max_frames, state.positions.shape, previous_body.shape, inv_perm=inv_perm, skin=skin,
    )
    recorder.record(state.frame, state.positions, previous_body)

    failure = None
    can_batch = solver.config.cuda_graph
    strides = (save_stride, check_stride) if can_batch else (1,)
    try:
        while state.frame < steps:
            start = state.frame
            step = min(min((start // stride + 1) * stride for stride in strides), steps)
            controls = []
            for frame in range(start + 1, step + 1):
                t = frame * dt
                body = scene.body_at(t)
                pins = scene.pins_at(t).to(device) if solver.has_pins else None
                att = scene.targets(body) if has_attachments and joint_body is None else None
                controls.append(Control(previous_body, body, pins, att))
                previous_body = body

            measure_step = step % check_stride == 0 or step == steps
            with torch.no_grad():
                if joint_body is None:
                    terms = solver.step_many(state, controls, compute_last_energy=measure_step)
                else:
                    terms = joint_body.step_many(state, controls, compute_last_energy=measure_step)
                    body = joint_body.positions

            if step % save_stride == 0 or step == steps:
                recorder.record(state.frame, state.positions, body)
            if measure_step:
                row = compute_metrics(state, model, solver, joint_body, body, terms, dt, time.monotonic() - started)
                line = json.dumps(row)
                with (out / "metrics.jsonl").open("a") as handle:
                    handle.write(line + "\n")
                print(line, flush=True)
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        if recorder.saved_steps[-1] != state.frame:
            if joint_body is not None:
                actual_body = joint_body.positions
            else:
                actual_body = scene.body_at(state.frame * dt)
            recorder.record(state.frame, state.positions, actual_body)
        result = {
            "case": path.stem,
            "weights": str(checkpoint_path),
            "steps": state.frame,
            "total_steps": steps,
            "status": "failed" if failure else "complete",
            "failure": failure,
            "seconds": round(time.monotonic() - started, 3),
        }
        recorder.save(
            out,
            faces=orig_faces,
            body_faces=scene.body_faces,
            components=orig_components,
            face_components=face_components,
            dt=dt,
            save_stride=save_stride,
            result=result,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Model weights checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_rollout(args.config, args.weights, args.output)


if __name__ == "__main__":
    main()
