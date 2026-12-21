"""The mandible put into the validated occlusion on the Le Fort (surgeon, 2026-12-17 / 2026-12-20).

"Valider l'occlusion" (occlusion_record.py) saved the lower arch's relation to the anterior upper segment. The
anterior bony segment moves exactly as the Le Fort does, so the mandible's movement is  Le Fort movement @ relation:
the BSSO distal segment (and its followers: the lower teeth and the scans registered on them) goes there. While the
mandible is in occlusion it is recomputed every time the Le Fort moves (never a stored matrix) and its own
handles are locked: no hand adjustment, only by moving the Le Fort (surgeon, 2026-12-20).
"""

import bpy

from . import movement, occlusion_record, ortho_movement


def mandible(scene):
    """The BSSO distal segment, or None."""
    return movement.segment_of(scene, 'BSSO')


def problem(scene):
    """Why the mandible can't be put into occlusion now, or None."""
    if occlusion_record.saved(scene) is None:
        return "Validez d'abord l'occlusion (Assise de l'occlusion > Valider l'occlusion)"
    lefort = ortho_movement.segment(scene)
    if lefort is None:
        return "Séparez d'abord le Le Fort I"
    if not lefort.omfs_move.has_preop:
        return "Démarrez d'abord le mouvement du Le Fort"
    if mandible(scene) is None:
        return "Séparez d'abord la mandibule (BSSO)"
    return None


def snap(scene):
    """The mandible where the validated occlusion puts it on the Le Fort, wherever the Le Fort is now."""
    record = occlusion_record.saved(scene)
    lefort, seg = ortho_movement.segment(scene), mandible(scene)
    if record is None or lefort is None or seg is None or not lefort.omfs_move.has_preop:
        return False
    if not seg.omfs_move.has_preop:   # first use: the lower teeth (roots in the segment) and their scans follow it
        movement.init_segment(scene, seg, kind='BSSO', followers=ortho_movement.default_followers(scene, seg))
    movement.set_movement(scene, seg, movement.opening(scene, seg) @ movement.world_movement(scene, lefort)
                          @ record['lower'])   # opened about the condyles as before (condyle.py)
    seg.omfs_move.locked = True
    return True


def after_apply(scene, obj):
    """Hook of movement.apply: the Le Fort moved, the mandible in occlusion follows."""
    if movement.preset_of(obj) == 'LEFORT' and scene.omfs_lefort.mmf_from_occlusion:
        snap(scene)


class OMFS_OT_snap_mandible(bpy.types.Operator):
    """Mettre la mandibule (segment distal et dents du bas) dans l'occlusion validée sur le Le Fort, où qu'il soit.
    Elle suit ensuite le Le Fort ; elle ne se bouge plus à la main"""
    bl_idname = "omfs.snap_mandible"
    bl_label = "Mandibule en occlusion sur le Le Fort"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        why = problem(scene)
        if why:
            self.report({'ERROR'}, why)
            return {'CANCELLED'}
        scene.omfs_lefort.mmf_from_occlusion = True
        snap(scene)
        scene.omfs_movement.segment = ortho_movement.segment(scene)   # the block is moved by the Le Fort's handles
        return {'FINISHED'}


class OMFS_OT_release_mandible(bpy.types.Operator):
    """La mandibule ne suit plus le Le Fort (elle reste où elle est, ses poignées sont rendues)"""
    bl_idname = "omfs.release_mandible"
    bl_label = "Détacher la mandibule"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        scene.omfs_lefort.mmf_from_occlusion = False
        seg = mandible(scene)
        if seg is not None:
            seg.omfs_move.locked = False
        return {'FINISHED'}


classes = (OMFS_OT_snap_mandible, OMFS_OT_release_mandible)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    movement.after_apply.append(after_apply)


def unregister():
    if after_apply in movement.after_apply:
        movement.after_apply.remove(after_apply)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
