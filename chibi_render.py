"""
chibi_reel.py — alat bikin konten 9:16 dari avatar chibi 3D (Blender headless, CPU).

Dua mode:

1) --rigged  (paling stabil): satu GLB yang sudah mesh+rig+animasi jadi.
   blender -b --factory-startup --python tool/chibi_reel.py -- \
     --rigged ~/projects/vizcom-3d/rigged-v31/chibi-animated-v31.glb \
     --anim "RT_Talking" --seconds 3 --res 1080x1920 --samples 48 \
     --camera medium --out out/reels/talking-01.mp4

2) --mesh + --rig-glb: mesh AI baru (mis. Hunyuan) + rig yang sudah punya animasi.
   Bobot dihitung sendiri karena bone-heat Blender gagal di mesh AI.
   blender -b --factory-startup --python tool/chibi_reel.py -- \
     --mesh hunyuan/out/chibi-apose-tex.glb \
     --rig-glb ~/projects/vizcom-3d/rigged-v31/chibi-animated-v31.glb \
     --anim "RT_Waving Gesture" --seconds 3 --out out/reels/wave-01.mp4

Output: MP4 H.264 yuv420p +faststart, siap upload ke Reels/TikTok/Shorts.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--rigged", default="", help="GLB jadi (mesh+rig+animasi), skip skinning")
    p.add_argument("--mesh", default="", help="GLB mesh bertekstur tanpa rig")
    p.add_argument("--rig-glb", default="", help="GLB dengan armature + action")
    p.add_argument("--anim", default="RT_Talking")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--res", default="1080x1920")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--frames-dir", default="")
    p.add_argument("--out", default="", help="path mp4 (wajib kalau bukan --still-only)")
    p.add_argument("--still-only", action="store_true")
    p.add_argument("--rest-pose", action="store_true")
    p.add_argument("--camera", default="full", choices=["full", "medium", "closeup"])
    p.add_argument("--bg", type=float, default=0.045)
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--gpu", action="store_true", help="pakai CUDA (Colab T4 / GPU host); default CPU")
    return p.parse_args(argv)


def world_size(obj):
    bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(v[i] for v in bb) for i in range(3)))
    hi = Vector((max(v[i] for v in bb) for i in range(3)))
    return lo, hi, hi - lo


def skin_by_distance(mesh, rig, bone_names, power=4.0, k=3, smooth_iters=4):
    """Bobot ∝ 1/d^power ke k bone terdekat, lalu smoothing di atas topologi.

    Dipakai karena bone-heat Blender gagal di mesh AI (multi-shell) dan transfer bobot
    dari rig lama melumerkan badan. Guard kiri/kanan mencegah tangan kanan menarik
    sisi kiri badan.
    """
    import numpy as np

    mw = mesh.matrix_world
    verts = np.array([mw @ v.co for v in mesh.data.vertices], dtype=np.float64)
    n = len(verts)

    segs, sides = [], []
    for name in bone_names:
        b = rig.data.bones[name]
        h = np.array(rig.matrix_world @ b.head_local)
        t = np.array(rig.matrix_world @ b.tail_local)
        side = 0
        if name.endswith(".L") or name.endswith(".R"):
            side = 1 if h[0] > 0 else -1
        segs.append((h, t))
        sides.append(side)

    W = np.zeros((n, len(bone_names)), dtype=np.float64)
    for j, ((h, t), side) in enumerate(zip(segs, sides)):
        d = t - h
        l2 = float(d @ d) or 1e-9
        rel = verts - h
        tt = np.clip((rel @ d) / l2, 0.0, 1.0)
        dist = np.linalg.norm(verts - (h + tt[:, None] * d), axis=1)
        if side:
            dist = np.where((verts[:, 0] * side) < 0, dist + 1e6, dist)
        W[:, j] = 1.0 / np.power(np.maximum(dist, 1e-4), power)

    if k < W.shape[1]:
        drop = np.argpartition(-W, k, axis=1)[:, k:]
        np.put_along_axis(W, drop, 0.0, axis=1)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    edges = np.array([e.vertices[:] for e in mesh.data.edges], dtype=np.int64)
    if len(edges):
        for _ in range(smooth_iters):
            acc = W.copy()
            cnt = np.ones(n, dtype=np.float64)
            np.add.at(acc, edges[:, 0], W[edges[:, 1]])
            np.add.at(acc, edges[:, 1], W[edges[:, 0]])
            np.add.at(cnt, edges[:, 0], 1.0)
            np.add.at(cnt, edges[:, 1], 1.0)
            W = 0.5 * W + 0.5 * (acc / cnt[:, None])
            W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    W[W < 0.01] = 0.0
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    for j, name in enumerate(bone_names):
        vg = mesh.vertex_groups[name]
        for i in np.nonzero(W[:, j])[0]:
            vg.add([int(i)], float(W[i, j]), "REPLACE")


def prepare_mesh(a, rig, src):
    """Mesh AI baru → ternormalisasi, di-skin ke rig (yang sudah diskalakan ke mesh)."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=a.mesh)
    new_objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not new_objs:
        raise SystemExit("mesh baru tidak ketemu")
    mesh = max(new_objs, key=lambda o: len(o.data.vertices))
    for o in new_objs:
        if o is not mesh:
            bpy.data.objects.remove(o, do_unlink=True)

    src_lo, src_hi, src_dim = world_size(src)

    # normalisasi: kaki di z=0, pusat XY di 0, transform di-apply ke vertex
    m_lo, m_hi, m_dim = world_size(mesh)
    mesh.location.x -= (m_lo.x + m_hi.x) / 2
    mesh.location.y -= (m_lo.y + m_hi.y) / 2
    mesh.location.z -= m_lo.z
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.view_layer.update()
    m_lo, m_hi, m_dim = world_size(mesh)

    # RIG yang diskalakan ke mesh (bukan mesh yang diskalakan) → animasi tetap sah
    s = m_dim.z / src_dim.z
    rig.scale = (s, s, s)
    rig.location = (-(src_lo.x + src_hi.x) / 2 * s, -(src_lo.y + src_hi.y) / 2 * s, -src_lo.z * s)
    bpy.context.view_layer.update()

    # pose import glTF menyisakan pose frame-1 → clear supaya rest = mesh bersih
    for pb in rig.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()

    for vg in list(mesh.vertex_groups):
        mesh.vertex_groups.remove(vg)
    bone_names = [b.name for b in rig.data.bones]
    for name in bone_names:
        mesh.vertex_groups.new(name=name)
    skin_by_distance(mesh, rig, bone_names)

    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_NAME")
    mesh.matrix_parent_inverse = rig.matrix_world.inverted()
    bpy.data.objects.remove(src, do_unlink=True)
    print(f"BINDDBG method=distance vgroups={len(mesh.vertex_groups)}")
    return mesh


def setup_scene(a, res_x, res_y, mesh, action, rig):
    sc = bpy.context.scene
    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    if a.gpu:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.refresh_devices()
            devs = [d for d in prefs.devices if d.type == "CUDA"]
            if not devs:
                raise RuntimeError("no CUDA device")
            for d in prefs.devices:
                d.use = d.type == "CUDA"
            sc.cycles.device = "GPU"
            print("GPUDEV " + ",".join(d.name for d in devs))
        except Exception as e:  # fall back to CPU rather than fail the render
            print(f"GPUNO {e}")
            sc.cycles.device = "CPU"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True
    sc.render.fps = a.fps
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"

    if a.transparent:
        sc.render.film_transparent = True
        sc.render.image_settings.color_mode = "RGBA"

    world = bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (a.bg, a.bg + 0.008, a.bg + 0.02, 1)
    bg.inputs[1].default_value = 0.0 if a.transparent else 1.0

    # bounds dari vertex hasil evaluasi (sudah terdeformasi), bukan bound_box objek
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    tmp = ev.to_mesh()
    mw = ev.matrix_world
    co = [mw @ v.co for v in tmp.vertices]
    e_lo = Vector((min(v[i] for v in co) for i in range(3)))
    e_hi = Vector((max(v[i] for v in co) for i in range(3)))
    ev.to_mesh_clear()
    lo, hi, dim = e_lo, e_hi, e_hi - e_lo
    center = (lo + hi) / 2
    h, w, d = max(dim.z, 1e-4), max(dim.x, 1e-4), max(dim.y, 1e-4)

    if a.camera == "full":
        frame_h, frame_w, aim_z = h * 1.08, w * 1.35, lo.z + h * 0.50
    elif a.camera == "closeup":
        frame_h, frame_w, aim_z = h * 0.58, w * 1.10, lo.z + h * 0.76
    else:
        frame_h, frame_w, aim_z = h * 0.88, w * 1.25, lo.z + h * 0.56

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 55
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    # 9:16 itu sempit → FOV horizontal sering jadi faktor pembatas, bukan tinggi
    sensor_w = cam_data.sensor_height * res_x / res_y
    vfov = 2 * math.atan(cam_data.sensor_height / 2 / cam_data.lens)
    hfov = 2 * math.atan(sensor_w / 2 / cam_data.lens)
    dist = max(frame_h / 2 / math.tan(vfov / 2), frame_w / 2 / math.tan(hfov / 2)) + d / 2
    dist *= 1.02

    aim = Vector((center.x, center.y, aim_z))
    cam.location = Vector((center.x, center.y - dist, aim_z))
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    print(f"CAMDBG h={h:.3f} w={w:.3f} dist={dist:.3f} aim_z={aim_z:.3f}")

    def add_area(name, loc, energy, size, rot):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.size = size
        o = bpy.data.objects.new(name, ld)
        o.location = loc
        o.rotation_euler = rot
        sc.collection.objects.link(o)

    add_area("Key", (center.x - h * 1.4, center.y - h * 1.6, aim_z + h * 0.9),
             h * h * 220, h * 0.9, (math.radians(52), 0, math.radians(-40)))
    add_area("Fill", (center.x + h * 1.7, center.y - h * 1.1, aim_z + h * 0.5),
             h * h * 90, h * 1.2, (math.radians(74), 0, math.radians(58)))
    add_area("Rim", (center.x + h * 0.4, center.y + h * 1.5, aim_z + h * 0.9),
             h * h * 150, h * 0.7, (math.radians(120), 0, math.radians(190)))

    if a.transparent:
        return sc
    bpy.ops.mesh.primitive_plane_add(size=h * 8, location=(center.x, center.y, lo.z - 0.001))
    floor = bpy.context.active_object
    floor.name = "Floor"
    m = bpy.data.materials.new("FloorMat")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (a.bg + 0.02, a.bg + 0.02, a.bg + 0.025, 1)
    bsdf.inputs["Roughness"].default_value = 0.55
    floor.data.materials.append(m)
    return sc


def main():
    a = parse_args()
    res_x, res_y = (int(v) for v in a.res.lower().split("x"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    if not a.rigged and not (a.mesh and a.rig_glb):
        raise SystemExit("pakai --rigged, atau --mesh + --rig-glb")
    if not a.still_only and not a.out:
        raise SystemExit("--out wajib kalau bukan --still-only")

    if a.rigged:
        bpy.ops.import_scene.gltf(filepath=a.rigged)
        rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        mesh = max([o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig],
                   key=lambda o: len(o.data.vertices))
        for o in list(bpy.data.objects):
            if o.type == "MESH" and o is not mesh:
                bpy.data.objects.remove(o, do_unlink=True)
    else:
        bpy.ops.import_scene.gltf(filepath=a.rig_glb)
        rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        src = next(o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig)
        mesh = prepare_mesh(a, rig, src)

    if a.anim not in bpy.data.actions:
        raise SystemExit(f"action '{a.anim}' tidak ada. Ada: {[x.name for x in bpy.data.actions]}")
    action = bpy.data.actions[a.anim]

    if not a.rest_pose:
        if not rig.animation_data:
            rig.animation_data_create()
        rig.animation_data.action = action
        slots = list(getattr(action, "slots", []))
        if slots:  # Blender 4.4+: tanpa slot, action tidak mengevaluasi apa pun
            cand = [s for s in slots if s.identifier.endswith(rig.name)] or slots
            rig.animation_data.action_slot = cand[0]

    f0 = int(round(action.frame_range[0])) if not a.rest_pose else 1
    total = max(1, int(a.seconds * a.fps))
    bpy.context.scene.frame_start = f0
    bpy.context.scene.frame_end = f0 + total - 1
    bpy.context.view_layer.update()

    sc = setup_scene(a, res_x, res_y, mesh, action, rig)

    frames_dir = a.frames_dir or tempfile.mkdtemp(prefix="chibi_reel_")
    os.makedirs(frames_dir, exist_ok=True)
    sc.render.filepath = os.path.join(frames_dir, "f_")

    if a.still_only:
        sc.frame_set(f0 + total // 2)
        sc.render.filepath = os.path.join(frames_dir, "still.png")
        bpy.ops.render.render(write_still=True)
        print(f"STILL_OK {sc.render.filepath}")
        return

    bpy.ops.render.render(animation=True)
    print(f"FRAMES_OK {frames_dir}")

    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(a.fps), "-start_number", str(f0),
        "-i", os.path.join(frames_dir, "f_%04d.png"),
        "-frames:v", str(total),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart", out,
    ], check=True)
    print(f"VIDEO_OK {out}")
    if not a.frames_dir:
        shutil.rmtree(frames_dir, ignore_errors=True)


if __name__ == "__main__":
    main()