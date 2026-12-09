import math

import numpy as np
import torch
import trimesh

from nedo.scene import Scene


def _to_tensor(values, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(values), dtype=dtype, device=device)


def _cloth_sphere_scene(scene: dict, device) -> Scene:
    n = scene["resolution"]
    side = scene["side"]
    radius = scene["sphere_radius"]
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    base = np.stack((x, np.full_like(x, 2 * radius + scene["height"]), z), axis=-1).reshape(-1, 3)

    layers = []
    for i in range(scene["layers"]):
        angle = math.radians(i * scene.get("layer_rotation_step_degrees", 0.0))
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        layers.append(base @ rotation.T + [0, i * scene["layer_gap"], 0])
    rest = _to_tensor(np.concatenate(layers), device)

    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    faces = _to_tensor(np.concatenate([tri + i * n * n for i in range(scene["layers"])]), device, torch.long)

    sphere = trimesh.creation.icosphere(subdivisions=scene["sphere_subdivisions"], radius=radius)
    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    for _ in range(3):
        ground = ground.subdivide()
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    sphere_vertices = _to_tensor(sphere.vertices, device)
    ground_vertices = _to_tensor(ground.vertices, device)
    body_faces = _to_tensor(np.concatenate((sphere.faces, ground.faces + len(sphere.vertices))), device, torch.long)
    sphere_offset = rest.new_tensor([0, radius, 0])

    def body_at(t: float) -> torch.Tensor:
        fraction = np.clip((t - scene["settle_seconds"]) / scene["rotation_seconds"], 0.0, 1.0)
        angle = 2 * math.pi * (6 * fraction**5 - 15 * fraction**4 + 10 * fraction**3)
        c, s = math.cos(angle), math.sin(angle)
        rotation = _to_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], device)
        return torch.cat((sphere_vertices @ rotation.T + sphere_offset, ground_vertices))

    duration = scene["settle_seconds"] + scene["rotation_seconds"] + scene["hold_seconds"]
    return Scene.procedural(
        rest=rest,
        faces=faces,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.repeat(np.arange(scene["layers"]), n * n),
        body_faces=body_faces,
        times=np.array([0.0, duration]),
        body_at=body_at,
        device=device,
    )


def _twist_scene(plan: dict, directory, dt: float, device) -> Scene:
    scene = plan["scene"]
    cloth = Scene.from_dir(directory / plan["sequence"], device)
    rest = cloth.rest
    mask = torch.isclose(rest[:, 1], rest[:, 1].min()) | torch.isclose(rest[:, 1], rest[:, 1].max())
    initial = rest[mask].clone()
    signs = initial[:, 1].sign()
    twist_steps = round(2 * math.pi * scene["turns_per_side"] / scene["angular_velocity"] / dt) + 1
    max_elapsed = (twist_steps - 1) * dt

    frames = torch.arange(1, twist_steps + 1, device=device, dtype=torch.float64)
    elapsed_vec = (frames * dt - dt).clamp(0.0, max_elapsed).to(initial.dtype)
    angles = (signs[None, :] * elapsed_vec[:, None]) * scene["angular_velocity"]
    cos, sin = angles.cos(), angles.sin()
    pin_frames = initial.expand(twist_steps, -1, -1).clone()
    pin_frames[..., 0] = initial[:, 0] * cos + initial[:, 2] * sin
    pin_frames[..., 2] = -initial[:, 0] * sin + initial[:, 2] * cos

    def pins_at(t: float) -> torch.Tensor:
        if t <= dt:
            return pin_frames[0]
        if t >= twist_steps * dt:
            return pin_frames[-1]
        step = round(t / dt)
        if abs(t - step * dt) <= 1e-9 * max(1.0, t):
            return pin_frames[step - 1]
        elapsed = min(max(0.0, t - dt), max_elapsed)
        angle = signs * (elapsed * scene["angular_velocity"])
        target = initial.clone()
        target[:, 0] = initial[:, 0] * angle.cos() + initial[:, 2] * angle.sin()
        target[:, 2] = -initial[:, 0] * angle.sin() + initial[:, 2] * angle.cos()
        return target

    cloth.times = np.array([0.0, twist_steps * dt])
    cloth.pin_mask = mask
    cloth.pins_fn = pins_at
    cloth.prescribe_before_step = True
    return cloth


def _squishy_ball_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        vertices = mesh["vertices"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
    center = (vertices.min(0) + vertices.max(0)) / 2
    vertices = (vertices - center) * (scene["diameter"] / np.ptp(vertices, axis=0).max())
    for axis, degrees in enumerate(scene.get("tilt_degrees", [0.0, 0.0, 0.0])):
        rot = trimesh.transformations.rotation_matrix(math.radians(degrees), np.eye(3)[axis])[:3, :3]
        vertices = vertices @ rot.T
    vertices[:, 1] += scene["drop_height"] - vertices[:, 1].min()
    rest = _to_tensor(vertices, device)

    ground = trimesh.creation.box(extents=[scene["ground_side"], scene["ground_thickness"], scene["ground_side"]])
    ground.apply_translation([0, -scene["ground_thickness"] / 2, 0])
    ground_vertices = _to_tensor(ground.vertices, device)
    ground_faces = _to_tensor(ground.faces, device, torch.long)

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        body_faces=ground_faces,
        times=np.array([0.0, scene["duration"]]),
        body_at=lambda _t: ground_vertices,
        device=device,
        tets=_to_tensor(tets, device, torch.long),
    )


def _teapot_scene(plan: dict, directory, device) -> Scene:
    scene = plan["scene"]
    with np.load((directory / plan["sequence"]).resolve()) as mesh:
        rest_np = mesh["rest"].astype(np.float64)
        tets = mesh["tets"].astype(np.int64)
        has_skin = "skin_tets" in mesh
        skin_tets = _to_tensor(mesh["skin_tets"], device, torch.long) if has_skin else None
        skin_weights = _to_tensor(mesh["skin_weights"], device) if has_skin else None
        skin_faces = _to_tensor(mesh["faces"], device, torch.long) if has_skin else None
    init = scene["initialization"]
    if init == "flat":
        start_np = rest_np.copy()
        start_np[:, 1] = 0.0
    elif init == "random":
        rng = np.random.default_rng(scene["seed"])
        start_np = rng.uniform(rest_np.min(0), rest_np.max(0), rest_np.shape)
    else:
        raise ValueError(f"unknown teapot initialization: {init}")

    rest = _to_tensor(rest_np, device)
    return Scene.procedural(
        rest=rest,
        positions=_to_tensor(start_np, device),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        tets=_to_tensor(tets, device, torch.long),
        skin_tets=skin_tets,
        skin_weights=skin_weights,
        skin_faces=skin_faces,
    )


def _cuboid_tets(nx: int, ny: int, nz: int, cell_size: float):
    """Build a Kuhn-split tetrahedral cuboid (6 tetrahedra per cell) with positive volumes."""
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    rest = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3).astype(np.float64) * cell_size
    cx, cy, cz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    cells = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    tets = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [cells]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        tets.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    tets = np.concatenate(tets, axis=0)
    edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return rest, tets


def _layered_beam_scene(plan: dict, device) -> Scene:
    scene = plan["scene"]
    nx, ny, nz = scene["cells"]
    cell_size = scene["cell_size"]
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell_size)
    dist = rest_np[:, 0].copy()
    pin_np = dist < 1e-8
    band_len = nx * cell_size / scene["bands"]
    tet_band = np.floor(dist[tets_np].mean(1) / band_len).astype(np.int64) % 2

    if scene.get("vertical", False):
        rest_np = rest_np[:, [1, 0, 2]].copy()
        rest_np[:, 1] *= -1.0

    tet_density = None
    if "band_densities" in scene:
        densities = np.asarray(scene["band_densities"], dtype=np.float32)
        tet_density = _to_tensor(densities[tet_band], device)

    tet_stiffness_scale = None
    if "band_young" in scene:
        youngs = np.asarray(scene["band_young"], dtype=np.float64)
        base_young = float((plan.get("material") or {}).get("young_modulus", youngs[0]))
        tet_stiffness_scale = _to_tensor((youngs[tet_band] / base_young).astype(np.float32), device)

    rest = _to_tensor(rest_np, device)
    pin_mask = _to_tensor(pin_np, device, torch.bool)
    pin_targets = rest[pin_mask].clone()

    return Scene.procedural(
        rest=rest,
        positions=rest.clone(),
        velocity=torch.zeros_like(rest),
        components=np.zeros(len(rest), dtype=np.int64),
        times=np.array([0.0, scene["duration"]]),
        device=device,
        pin_mask=pin_mask,
        pins_at=lambda _t: pin_targets,
        tets=_to_tensor(tets_np, device, torch.long),
        tet_density=tet_density,
        tet_stiffness_scale=tet_stiffness_scale,
        tet_components=tet_band,
    )


def generated_scene(plan: dict, directory, dt: float, device) -> Scene:
    kind = plan["scene"]["type"]
    if kind == "cloth_sphere":
        return _cloth_sphere_scene(plan["scene"], device)
    if kind == "twist":
        return _twist_scene(plan, directory, dt, device)
    if kind == "squishy_ball":
        return _squishy_ball_scene(plan, directory, device)
    if kind == "teapot":
        return _teapot_scene(plan, directory, device)
    if kind == "layered_beam":
        return _layered_beam_scene(plan, device)
    raise ValueError(f"unknown scene type: {kind}")
