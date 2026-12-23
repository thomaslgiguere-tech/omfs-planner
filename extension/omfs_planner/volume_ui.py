"""Panels of the Segmentation workspace: the "Segmentation" tab of its scene (opened from Nouveau cas)."""

import bpy

from . import mandible_fusion, params, volume_scene
from .ui import draw_text


class VolumePanel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Segmentation"

    @classmethod
    def poll(cls, context):
        return context.scene.omfs_volume.is_volume_scene


def pieces_text(obj):
    """(icon, text) for the piece count of a structure, with a warning when there are more than expected."""
    found = volume_scene.piece_volumes(obj)
    if found is None:
        return 'SORTTIME', "calcul…"
    if not found:
        return 'INFO', "vide"
    expected = params.VOL_EXPECTED_PIECES.get(volume_scene.structure_name(obj))
    text = f"{len(found)} morceau{'x' if len(found) > 1 else ''}"
    if expected is not None and len(found) > expected:
        sizes = ", ".join(f"{v / 1000:.1f}" for v in found[:4])
        return 'ERROR', f"{text}: {sizes} cm³"
    return ('CHECKMARK' if expected is not None else 'BLANK1'), f"{text} · {sum(found) / 1000:.1f} cm³"


class OMFS_PT_volume_structures(VolumePanel):
    bl_label = "Structures"
    bl_idname = "OMFS_PT_volume_structures"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        volume = volume_scene.volume_of(scene)
        hounsfield = scene.omfs_volume.hounsfield
        if mandible_fusion.running(volume):
            layout.label(text="Mandibule : calcul en cours…", icon='SORTTIME')
        if volume is None:
            draw_text(layout, context, "Les voxels ne sont plus en mémoire (Blender a été relancé): rouvrez le "
                                       "fichier pour corriger. Les surfaces affichées peuvent encore être importées.")
            if hounsfield:
                layout.operator("omfs.volume_hounsfield", icon='FILE_VOLUME').filepath = scene.omfs_volume.path
            else:
                layout.operator("omfs.volume_open", icon='FILE_VOLUME').filepath = scene.omfs_volume.path
        elif hounsfield:
            layout.label(text=f"{bpy.path.basename(scene.omfs_volume.path.rstrip('/'))[-30:]} · unités Hounsfield",
                         icon='FILE_VOLUME')
            layout.label(text=f"Valeurs du CBCT : {volume.data.min():.0f} à {volume.data.max():.0f} HU")
        else:
            kind = "probabilités" if volume.probabilities else "étiquettes"
            layout.label(text=f"{bpy.path.basename(scene.omfs_volume.path)[-34:]} · {kind}", icon='FILE_VOLUME')
        for obj in volume_scene.structures(scene):
            box = layout.box()
            row = box.row(align=True)
            row.prop(obj, "hide_viewport", text="", emboss=False, icon='HIDE_ON' if obj.hide_viewport else 'HIDE_OFF')
            row.prop(obj, "color", text="")
            row.label(text=volume_scene.structure_name(obj))
            icon, text = pieces_text(obj)
            box.label(text=text, icon=icon)
            if obj.hide_viewport:
                continue
            props = obj.omfs_vol
            col = box.column(align=True)
            if hounsfield:
                row = col.row(align=True)
                row.scale_y = 1.3
                row.prop(props, "hu")
            elif volume is None or volume.probabilities:
                col.prop(props, "threshold")
            col.prop(props, "min_piece")
            row = col.row(align=True)
            row.prop(props, "smooth")
            row.prop(props, "simplify")
            col.prop(props, "cavities")


class OMFS_PT_volume_mandible(VolumePanel):
    bl_label = "Mandibule par unités Hounsfield"
    bl_idname = "OMFS_PT_volume_mandible"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and not context.scene.omfs_volume.hounsfield

    def draw(self, context):
        layout, scene = self.layout, context.scene
        volume = volume_scene.volume_of(scene)
        if mandible_fusion.running(volume):
            layout.label(text="Calcul en cours (environ 1 min)…", icon='SORTTIME')
            layout.operator("omfs.mandible_fusion_cancel", icon='CANCEL')
            return
        problem = mandible_fusion.problem(scene)
        if problem is not None:
            draw_text(layout, context, problem)
            return
        report = volume.report
        if mandible_fusion.applied(volume):
            layout.label(text=f"Ajustée au CBCT : {report['volume_ia']:.1f} → {report['volume']:.1f} cm³", icon='CHECKMARK')
            col = layout.column(align=True)
            col.label(text=f"Ajouté {report['ajoute']:.1f} cm³, retiré {report['retire']:.1f} cm³")
            col.label(text=f"Dont {report['repris_au_maxillaire']:.1f} cm³ repris au maxillaire")
        else:
            draw_text(layout, context, "Mandibule de l'IA. L'ajuster : sa surface vient du CBCT loin des dents ; dents et "
                                       "canal inchangés.")
        if volume.message:
            draw_text(layout, context, volume.message)
        if report is not None:
            layout.prop(scene.omfs_volume, "mandible_hu")
        row = layout.row()
        row.scale_y = 1.3
        row.operator("omfs.mandible_fusion", icon='MOD_REMESH',
                     text="Recalculer" if mandible_fusion.applied(volume) else "Ajuster la mandibule au CBCT")
        if mandible_fusion.applied(volume) and volume.undo[-1] is volume.fusion:
            layout.operator("omfs.volume_undo", icon='LOOP_BACK', text="Revenir à la mandibule de l'IA")


class OMFS_PT_volume_correct(VolumePanel):
    bl_label = "Corriger un morceau"
    bl_idname = "OMFS_PT_volume_correct"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and not context.scene.omfs_volume.hounsfield

    def draw(self, context):
        layout = self.layout
        draw_text(layout, context, "Un morceau mal étiqueté (ex. un bout de « maxillaire » collé à la mandibule): "
                                   "choisissez à qui le donner, puis cliquez-le dans la vue.")
        layout.prop(context.scene.omfs_volume, "target")
        row = layout.row(align=True)
        row.scale_y = 1.3
        row.operator("omfs.volume_reassign", icon='EYEDROPPER')
        layout.operator("omfs.volume_undo", icon='LOOP_BACK')


class OMFS_PT_volume_finish(VolumePanel):
    bl_label = "Importer"
    bl_idname = "OMFS_PT_volume_finish"

    def draw(self, context):
        layout = self.layout
        warnings = [volume_scene.structure_name(o) for o in volume_scene.structures(context.scene) if pieces_text(o)[0] == 'ERROR']
        if warnings:
            draw_text(layout, context, "À vérifier: " + ", ".join(warnings) + " en plusieurs morceaux.")
        busy = mandible_fusion.running(volume_scene.volume_of(context.scene))
        if busy:
            draw_text(layout, context, "La mandibule est en cours d'ajustement : attendez la fin, ou arrêtez le calcul.")
        row = layout.row()
        row.enabled = not busy
        row.scale_y = 1.5
        row.operator("omfs.volume_import", icon='IMPORT')
        layout.operator("omfs.volume_back", icon='LOOP_BACK')


classes = (OMFS_PT_volume_structures, OMFS_PT_volume_mandible, OMFS_PT_volume_correct, OMFS_PT_volume_finish)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
