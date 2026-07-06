bl_info = {
    "name": "FBX -> NumPy + OBJ Exporter",
    "version": (1, 2, 0),
    "blender": (3, 5, 0),
    "location": "View3D > Sidebar > FBX NumPy",
    "description": "Export FBX animation data to NumPy and mesh to OBJ",
    "category": "Import-Export",
}

import bpy
import numpy as np
import os
import bmesh

# Safe redraw
def safe_redraw():
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
    except:
        pass


# Clear scene
def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)

    for block in bpy.data.meshes:
        bpy.data.meshes.remove(block, do_unlink=True)
    for block in bpy.data.armatures:
        bpy.data.armatures.remove(block, do_unlink=True)
    for block in bpy.data.materials:
        bpy.data.materials.remove(block, do_unlink=True)


# Export mesh as OBJ
def export_mesh_as_obj(mesh_obj, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()

    with open(filepath, "w") as f:

        # NOTE: vertices are written in Blender's native space (Z-up, no axis
        # conversion here) because the Unity side re-discovers the transform on
        # import; otherwise flipping axes here would silently break VertexMapper.
        # Vertices
        for v in mesh.vertices:
            f.write(f"v {v.co.x} {v.co.y} {v.co.z}\n")

        # Normals
        for vn in mesh.vertices:
            f.write(f"vn {vn.normal.x} {vn.normal.y} {vn.normal.z}\n")

        # UVs
        uv_layer = mesh.uv_layers.active.data[:] if mesh.uv_layers.active else None
        if uv_layer:
            for loop in mesh.loops:
                uv = uv_layer[loop.index].uv
                f.write(f"vt {uv.x} {uv.y}\n")

        # Faces
        for poly in mesh.polygons:
            f.write("f ")
            for li in poly.loop_indices:
                loop = mesh.loops[li]
                vid = loop.vertex_index + 1
                nid = loop.vertex_index + 1

                if uv_layer:
                    tid = li + 1
                    f.write(f"{vid}/{tid}/{nid} ")
                else:
                    f.write(f"{vid}//{nid} ")
            f.write("\n")

    eval_obj.to_mesh_clear()


# Export FBX -> NumPy core
def export_fbx_to_numpy(fbx_path, out_dir, props=None):

    bpy.ops.import_scene.fbx(filepath=fbx_path, automatic_bone_orientation=False)
    scene = bpy.context.scene

    arm_obj = next((o for o in scene.objects if o.type == 'ARMATURE'), None)
    mesh_objs = [o for o in scene.objects if o.type == 'MESH']

    if not mesh_objs:
        raise RuntimeError("FBX contains no mesh objects.")

    # Combine meshes
    if len(mesh_objs) > 1:
        for o in mesh_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = mesh_objs[0]
        bpy.ops.object.join()
        mesh_obj = bpy.context.view_layer.objects.active
    else:
        mesh_obj = mesh_objs[0]

    # Handle armature or no armature
    if arm_obj is None:
        start_frame = scene.frame_start
        end_frame = scene.frame_end
        num_frames = end_frame - start_frame + 1
        bone_names = []
        weights = np.zeros((len(mesh_obj.data.vertices), 0), dtype=np.float32)
    else:
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj

        if not arm_obj.animation_data or not arm_obj.animation_data.action:
            raise RuntimeError("No animation found in armature")

        action = arm_obj.animation_data.action
        start_frame, end_frame = map(int, action.frame_range)

        num_frames = end_frame - start_frame + 1
        bone_names = [b.name for b in arm_obj.data.bones]
        bone_map = {name: i for i, name in enumerate(bone_names)}

        weights = np.zeros((len(mesh_obj.data.vertices), len(bone_names)), dtype=np.float32)
        for v in mesh_obj.data.vertices:
            for g in v.groups:
                name = mesh_obj.vertex_groups[g.group].name
                if name in bone_map:
                    weights[v.index, bone_map[name]] = g.weight

    os.makedirs(out_dir, exist_ok=True)

    # Rest vertices
    num_verts = len(mesh_obj.data.vertices)
    rest_vertices = np.zeros((num_verts, 3), dtype=np.float32)
    for v in mesh_obj.data.vertices:
        rest_vertices[v.index] = v.co[:]

    # Anim frames
    V = np.zeros((num_frames, num_verts, 3), dtype=np.float32)
    B = np.zeros((num_frames, len(bone_names), 4, 4), dtype=np.float32)
    spinner = ['|', '/', '-', '\\']

    base = os.path.splitext(os.path.basename(fbx_path))[0]

    for fi, frame in enumerate(range(start_frame, end_frame + 1)):
        scene.frame_set(frame)

        eval_obj = mesh_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        eval_mesh = eval_obj.to_mesh()

        if fi == 0:
            # --- Export Faces ---
            bm = bmesh.new()
            bm.from_mesh(eval_mesh)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.to_mesh(eval_mesh)
            bm.to_mesh(eval_mesh)
            eval_mesh.update()   # ensure polygons/loops are valid
            bm.free()

            faces = []
            for poly in eval_mesh.polygons:
                start = poly.loop_start
                count = poly.loop_total
                # Should be 3 after triangulate
                tri = [eval_mesh.loops[start + i].vertex_index for i in range(count)]
                faces.append(tri)

            faces = np.array(faces, dtype=np.int32)

            np.save(os.path.join(out_dir, f"{base}_faces.npy"), faces)

            # --- Export Vertex Normals ---
            vertex_normals = np.zeros((num_verts, 3), dtype=np.float32)
            for i, v in enumerate(eval_mesh.vertices):
                vertex_normals[i] = v.normal[:]
            np.save(os.path.join(out_dir, f"{base}_vertex_normals.npy"), vertex_normals)

            # --- Export Face Normals ---
            face_normals = np.zeros((len(eval_mesh.polygons), 3), dtype=np.float32)
            for i, p in enumerate(eval_mesh.polygons):
                face_normals[i] = p.normal[:]
            np.save(os.path.join(out_dir, f"{base}_face_normals.npy"), face_normals)

        for vi, v in enumerate(eval_mesh.vertices):
            V[fi, vi] = v.co[:]

        if arm_obj:
            for bi, bone in enumerate(arm_obj.pose.bones):
                # World-space alternative
                # B[fi, bi] = arm_obj.matrix_world @ bone.matrix
                # (VASILIS) Pose-space bone transforms needed:
                B[fi, bi] = bone.matrix.copy()

        eval_obj.to_mesh_clear()

        if props:
            props.status_text = f" Frame {fi+1}/{num_frames} {spinner[fi%4]}"
            props.status_color = (1,1,0)
            safe_redraw()

    np.save(os.path.join(out_dir, f"{base}_rest_vertices.npy"), rest_vertices)
    np.save(os.path.join(out_dir, f"{base}_weights.npy"), weights)
    np.save(os.path.join(out_dir, f"{base}_deformed_vertices.npy"), V)
    np.save(os.path.join(out_dir, f"{base}_bone_transforms.npy"), B)

    with open(os.path.join(out_dir, f"{base}_bone_names.txt"), "w") as f:
        for b in bone_names:
            f.write(b + "\n")

    return mesh_obj


# Operator
class FBXNUMPY_OT_export(bpy.types.Operator):
    bl_idname = "fbx_numpy.export"
    bl_label = "Export FBX -> NumPy + OBJ"

    def execute(self, context):
        props = context.scene.fbx_numpy_props

        if not props.fbx_path or not os.path.exists(props.fbx_path):
            props.status_text = " Invalid FBX path"
            props.status_color = (1,0,0)
            return {'CANCELLED'}

        if not props.out_dir:
            props.status_text = " Invalid NumPy folder"
            props.status_color = (1,0,0)
            return {'CANCELLED'}

        if not props.obj_out_dir:
            props.status_text = " Invalid OBJ output folder"
            props.status_color = (1,0,0)
            return {'CANCELLED'}

        try:
            clear_scene()

            fbx_name = os.path.splitext(os.path.basename(props.fbx_path))[0]

            # NumPy output folder: out_dir / fbx_name
            npy_dir = os.path.join(props.out_dir, fbx_name)
            os.makedirs(npy_dir, exist_ok=True)

            # OBJ output folder chosen by the user
            obj_dir = props.obj_out_dir
            os.makedirs(obj_dir, exist_ok=True)
            obj_path = os.path.join(obj_dir, fbx_name + ".obj")

            # Export data
            mesh_obj = export_fbx_to_numpy(props.fbx_path, npy_dir, props)
            export_mesh_as_obj(mesh_obj, obj_path)

            props.status_text = " Export complete!"
            props.status_color = (0,1,0)

        except Exception as e:
            props.status_text = f" Error: {e}"
            props.status_color = (1,0,0)
            return {'CANCELLED'}

        return {'FINISHED'}


# Properties
class FBXNUMPY_Properties(bpy.types.PropertyGroup):

    fbx_path: bpy.props.StringProperty(
        name="FBX File",
        subtype="FILE_PATH"
    )

    out_dir: bpy.props.StringProperty(
        name="NumPy Output Folder",
        subtype="DIR_PATH"
    )

    obj_out_dir: bpy.props.StringProperty(
        name="OBJ Output Folder",
        subtype="DIR_PATH"
    )

    status_text: bpy.props.StringProperty(default="")
    status_color: bpy.props.FloatVectorProperty(
        subtype="COLOR", size=3, default=(0,1,0)
    )


# UI panel
class FBXNUMPY_PT_panel(bpy.types.Panel):
    bl_label = "FBX -> NumPy + OBJ"
    bl_idname = "FBXNUMPY_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FBX Exporter"

    def draw(self, context):
        props = context.scene.fbx_numpy_props
        layout = self.layout

        box = layout.box()
        box.prop(props, "fbx_path")
        box.prop(props, "out_dir")
        box.prop(props, "obj_out_dir")

        layout.operator("fbx_numpy.export", icon="EXPORT")

        if props.status_text:
            row = layout.row()
            row.label(text=props.status_text)


# Register
classes = (
    FBXNUMPY_OT_export,
    FBXNUMPY_Properties,
    FBXNUMPY_PT_panel,
)

def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.fbx_numpy_props = bpy.props.PointerProperty(type=FBXNUMPY_Properties)

def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
    del bpy.types.Scene.fbx_numpy_props

if __name__ == "__main__":
    register()
