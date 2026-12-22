"""Panels (OMFS tab): "Ostéotomies orthognathiques" (Le Fort I and BSSO cuts, then the separation of the segments)
and "Mouvement du Le Fort" (the maxilla and the upper teeth moved as one block, live numbers)."""

import bpy

from . import cephalometry, condyle, intermediate, landmarks, movement, ortho_movement, reference_frame, splint
from . import ortho_osteotomy as ortho
from .ui import draw_segment_header, draw_soft_tissue, draw_text


def draw_split_stop(col, scene, p):
    """What stops the BSSO's vertical cut, and how close the whole path comes to the teeth."""
    text = {'TEETH': f"Arrêt en dehors des dents : {p.depth:.1f} mm de profondeur",
            'NERVE': f"Arrêt au nerf : {p.depth:.1f} mm de profondeur",
            'CLOSE': f"Dents trop près de la corticale : {p.depth:.1f} mm au minimum",
            'NONE': f"Ni dents ni nerf trouvés : {p.depth:.1f} mm par défaut",
            '': "Ancien tracé : bougez un point ou la distance"}[p.stop]
    row = col.row()
    row.alert = p.stop not in ('TEETH', 'NERVE')
    row.label(text=text, icon='ERROR' if row.alert else 'CHECKMARK')
    if p.stop and p.teeth_gap >= 0:
        row = col.row()
        row.alert = p.teeth_gap < scene.omfs_ortho_scene.teeth_distance / 2
        row.label(text=f"Dent la plus proche du trait : {p.teeth_gap:.1f} mm", icon='ERROR' if row.alert else 'BLANK1')


def draw_cut(layout, context, kind, label):
    scene = context.scene
    cut = ortho.find_cut(scene, kind)
    row = layout.row(align=True)
    row.operator("omfs.ortho_draw", text=label if cut is None else f"Retracer {label}",
                 icon='GREASEPENCIL' if cut is None else 'FILE_REFRESH').kind = kind
    if cut is not None:
        row.operator("omfs.ortho_remove", text="", icon='X').kind = kind
        col = layout.column(align=True)
        if ortho.is_split(cut):
            col.label(text=f"{len(ortho.vertical_points(cut))} points bleus (trait vertical) · "
                           f"{len(ortho.front_points(cut))} orange (G pour déplacer)", icon='BLANK1')
            p = cut.omfs_ortho
            if len(ortho.vertical_points(cut)) == 2:
                draw_split_stop(col, scene, p)
        else:
            col.label(text=f"{len(ortho.front_points(cut))} points (orange, G pour déplacer)", icon='BLANK1')
            col.label(text="Stops postérieurs (jonction ptérygo-maxillaire) :")
            row = col.row(align=True)
            for side, name in ortho.STOPS:
                placed = ortho.stop_point(cut, side) is not None
                row.operator("omfs.ortho_stop", text=f"{'Replacer' if placed else 'Stop'} {name}"
                             + (" (PTM)" if ortho.stop_from_ptm(cut, side) else ""),
                             icon='CHECKMARK' if placed else 'ADD').side = side
            if not ortho.stops_ready(cut):
                col.label(text="Ou placez PTM D / G (Landmarks) puis retracez : ils deviennent les stops", icon='INFO')


class OMFS_PT_ortho_osteotomy(bpy.types.Panel):
    bl_label = "Ostéotomies orthognathiques"
    bl_idname = "OMFS_PT_ortho_osteotomy"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return not scene.omfs_volume.is_volume_scene and not scene.omfs_print.is_print_scene

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        draw_text(layout, context, "Le Fort : cliquez des points sur l'os où passe la coupe, de face, puis Entrée ; "
                                   "les repères PTM D / G, s'ils sont placés, sont les stops postérieurs (sinon un "
                                   "clic de chaque côté à la jonction ptérygo-maxillaire, stops bleus) : la "
                                   "coupe s'y arrête et descend à 90°. BSSO : vue de côté, 2 points bleus sur la "
                                   "corticale vestibulaire (trait vertical, arrêté en dehors des dents ou au nerf), puis des points orange "
                                   "vers l'arrière jusqu'au cortex lingual.")
        for which, label, kinds in (('MAXILLA', "Maxillaire", (('LEFORT', "Le Fort I"),)),
                                    ('MANDIBLE', "Mandibule", (('BSSO_R', "BSSO droite"), ('BSSO_L', "BSSO gauche")))):
            box = layout.box()
            source = ortho.bone(scene, which)
            row = box.row()
            row.prop(scene.omfs_ortho_scene, "maxilla" if which == 'MAXILLA' else "mandible", text=label)
            if source is not None and getattr(scene.omfs_ortho_scene, "maxilla" if which == 'MAXILLA' else "mandible") is None:
                box.label(text=f"→ {source.name}", icon='BLANK1')
            if which == 'MANDIBLE':
                settings = scene.omfs_ortho_scene
                box.label(text="Arrêt du trait vertical (BSSO) :")
                box.row(align=True).prop(settings, "split_stop", expand=True)
                if settings.split_stop == 'TEETH':
                    box.prop(settings, "teeth_distance")
            for kind, text in kinds:
                draw_cut(box, context, kind, text)
            pieces = ortho.pieces_of(scene, source) if source is not None else []
            row = box.row(align=True)
            row.enabled = source is not None and bool(ortho.cuts(scene, source)) and all(
                ortho.is_split(c) or ortho.stops_ready(c) for c in ortho.cuts(scene, source))
            row.operator("omfs.ortho_separate", icon='MOD_BOOLEAN').which = which
            if pieces:
                row.operator("omfs.ortho_rejoin", icon='LOOP_BACK').which = which
                for piece in pieces:
                    box.label(text=piece.name, icon='CHECKMARK' if piece.omfs.role == 'SEGMENT' else 'LOCKED')


def signed(value):
    return f"{value:+.1f}"


class OMFS_PT_lefort_movement(bpy.types.Panel):
    bl_label = "Mouvement du Le Fort"
    bl_idname = "OMFS_PT_lefort_movement"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return OMFS_PT_ortho_osteotomy.poll(context)

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if reference_frame.find_frame(scene) is None:
            layout.label(text="Construisez d'abord le référentiel", icon='ERROR')
            return
        seg = ortho_movement.segment(scene)
        if seg is None:
            draw_text(layout, context, "Séparez d'abord le Le Fort I (Ostéotomies orthognathiques).")
            return
        if seg.omfs_move.has_preop:
            draw_soft_tissue(layout, context)
        props = seg.omfs_move
        if not props.has_preop:
            draw_text(layout, context, "Le Le Fort et les dents du haut bougeront ensemble, sur le référentiel "
                                       "(Frankfort, médiosagittal, coronal).")
            layout.operator("omfs.lefort_prepare", icon='PLAY')
            return
        draw_segment_header(layout, scene, seg)

        box = layout.box()   # what moves as one block
        box.label(text="Bougent ensemble", icon='LINKED')
        col = box.column(align=True)
        col.label(text=seg.name, icon='MESH_DATA')
        for i, item in enumerate(props.followers):
            row = col.row(align=True)
            row.label(text=item.obj.name if item.obj else "(supprimé)", icon='MESH_DATA')
            op = row.operator("omfs.remove_follower", text="", icon='X')
            op.segment_name, op.index = seg.name, i
        box.operator("omfs.add_follower", icon='ADD').segment_name = seg.name

        col = layout.column(align=True)
        col.label(text="Translation du pivot (mm), référentiel")
        col.prop(props, "anterior")
        col.prop(props, "up")
        col.prop(props, "left")
        col = layout.column(align=True)
        col.label(text="Rotation autour du pivot")
        col.prop(props, "pitch", text="Pitch (+ avant vers le haut)")
        col.prop(props, "roll", text="Roll (+ gauche vers le haut)")
        col.prop(props, "yaw", text="Yaw (+ avant vers la gauche)")
        layout.prop(props, "pivot_kind")

        rows = movement.tracked_rows(scene, seg)
        box = layout.box()
        box.label(text="Déplacement des points (mm)", icon='EMPTY_SINGLE_ARROW')
        if rows:
            grid = box.grid_flow(columns=5, even_columns=False, align=True)
            for text in ("", "Total", "Avance", "Haut", "Gauche"):
                grid.label(text=text)
            for name, _point, (left, anterior, up) in rows:
                grid.label(text=name)
                grid.label(text=f"{(left * left + anterior * anterior + up * up) ** 0.5:.1f}")
                for value in (anterior, up, left):
                    grid.label(text=signed(value))
        missing = [k for k in movement.preset(seg)['tracked'] if landmarks.find(scene, k) is None]
        if missing:
            draw_text(box, context, "À placer (Landmarks) : " + ", ".join(landmarks.BY_ID[k][1] for k in missing))

        box = layout.box()
        row = box.row(align=True)
        row.label(text="Plan occlusal / Frankfort", icon='MESH_PLANE')
        row.prop(scene.omfs_lefort, "show_plane", text="", icon='HIDE_OFF' if scene.omfs_lefort.show_plane else 'HIDE_ON')
        report = ortho_movement.occlusal_report(scene, seg)
        if report is None:
            draw_text(box, context, "Placez le milieu incisif du haut et les deux cuspides prémolaires (Landmarks).")
        else:
            (sag0, cant0), (sag1, cant1) = report
            col = box.column(align=True)
            col.label(text=f"Sagittal : {sag0:.1f}° → {sag1:.1f}°  ({sag1 - sag0:+.1f}°)")
            col.label(text=f"Cant : {cant0:.1f}° → {cant1:.1f}°  ({cant1 - cant0:+.1f}°)")
            col.label(text="Sagittal + : descend vers l'avant · cant + : gauche plus haut", icon='INFO')
        layout.prop(props, "show_labels", text="Étiquettes dans la vue")

        box = layout.box()   # the maxillomandibular block: the mandible in the validated occlusion
        box.label(text="Bloc maxillo-mandibulaire", icon='LINKED')
        from . import mandible_snap
        if scene.omfs_lefort.mmf_from_occlusion:
            row = box.row(align=True)
            row.label(text="Mandibule en occlusion : elle suit le Le Fort", icon='CHECKMARK')
            row.operator("omfs.release_mandible", text="", icon='UNLINKED')
        else:
            why = mandible_snap.problem(scene)
            row = box.row()
            row.scale_y = 1.3
            row.enabled = why is None
            row.operator("omfs.snap_mandible", icon='SNAP_ON')
            if why:
                box.label(text=why, icon='INFO')


class OMFS_PT_condyle(bpy.types.Panel):
    """The mandible opened about the condylar axis, and each proximal segment turned about its condyle (condyle.py)."""
    bl_label = "Rotation condylienne"
    bl_idname = "OMFS_PT_condyle"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return OMFS_PT_ortho_osteotomy.poll(context)

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        why = condyle.problem(scene)
        if not condyle.is_ready(scene):
            if why:
                draw_text(layout, context, why)
            row = layout.row()
            row.enabled = why is None
            row.operator("omfs.condyle_prepare", icon='PLAY')
            return
        props = scene.omfs_condyle
        box = layout.box()
        box.label(text="Toute la mandibule, axe des condyles", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        row = box.row(align=True)
        row.scale_y = 1.3
        row.prop(props, "opening", text="Ouverture (+) / fermeture", slider=True)
        row.operator("omfs.condyle_close", text="", icon='LOOP_BACK')
        moved = condyle.incisor_opening(scene)
        if moved is None:
            draw_text(box, context, "Placez le milieu incisif du bas pour lire l'ouverture en mm.")
        else:
            left, anterior, up = moved
            box.label(text=f"Aux incisives : {(left * left + anterior * anterior + up * up) ** 0.5:.1f} mm")
            box.label(text=", ".join(movement.describe(left, anterior, up)[:2]))
        box.prop(props, "show_axis")
        if condyle.axis_changed(scene):
            row = box.row()
            row.alert = True
            row.label(text="Les repères des condyles ont bougé", icon='ERROR')
            box.operator("omfs.condyle_axis", icon='FILE_REFRESH')

        found = condyle.proximals(scene)
        for kind, side in condyle.SIDES:
            obj = found.get(kind)
            box = layout.box()
            box.label(text=f"Proximal {side} (son condyle)", icon='BONE_DATA')
            if obj is None:
                box.label(text="Introuvable (BSSO de ce côté ?)", icon='INFO')
                continue
            if not obj.omfs_move.has_preop:
                box.operator("omfs.condyle_prepare", icon='PLAY')
                continue
            draw_segment_header(box, scene, obj)
            col = box.column(align=True)
            col.prop(obj.omfs_move, "pitch", text="Pitch (+ avant vers le haut)")
            col.prop(obj.omfs_move, "roll", text="Roll (+ gauche vers le haut)")
            col.prop(obj.omfs_move, "yaw", text="Yaw (+ avant vers la gauche)")
            for name, _point, (left, anterior, up) in movement.tracked_rows(scene, obj):
                box.label(text=f"{name} : " + ", ".join(movement.describe(left, anterior, up)), icon='EMPTY_SINGLE_ARROW')


class OMFS_PT_intermediate(bpy.types.Panel):
    """The arches of the intermediate splint: operated mandible, upper arch at pre-op (intermediate.py)."""
    bl_label = "Splint intermédiaire"
    bl_idname = "OMFS_PT_intermediate"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return OMFS_PT_ortho_osteotomy.poll(context)

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = scene.omfs_intermediate
        if not props.active:
            draw_text(layout, context, "Mandibule d'abord: la mandibule opérée contre l'arcade du haut en préop.")
        layout.row().prop(props, "source", expand=True)
        if props.source == 'SCANS':
            col = layout.column(align=True)
            for slot, label, found in zip(('upper', 'lower'), ("Haut", "Bas"), intermediate.sources(scene)):
                row = col.row(align=True)
                row.prop(props, slot, text=label)
                op = row.operator("omfs.arch_from_file", text="", icon='FILE_FOLDER')
                op.slot, op.owner = slot, "omfs_intermediate"
                if getattr(props, slot) is None and found is not None:
                    col.label(text=f"{label}: {found.name} (assise)", icon='LINKED')
        elif any(o is not None and splint.is_cbct(o) for o in intermediate.sources(scene)):
            draw_text(layout, context, "Couronnes du CBCT: moins précises qu'une empreinte pour un splint.")
        why = intermediate.problem(scene)
        if why:
            draw_text(layout, context, why)
        if not props.active:
            row = layout.row()
            row.enabled = why is None
            row.scale_y = 1.3
            row.operator("omfs.intermediate_enter", icon='PLAY')
            return

        box = layout.box()
        box.label(text="1. Ouverture de la mandibule", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        if condyle.is_ready(scene):
            row = box.row(align=True)
            row.scale_y = 1.3
            row.prop(scene.omfs_condyle, "opening", text="Ouverture", slider=True)
            row.operator("omfs.condyle_close", text="", icon='LOOP_BACK')
            box.operator("omfs.intermediate_contact", icon='SNAP_ON')
        else:
            draw_text(box, context, condyle.problem(scene) or "Pour ouvrir ou fermer autour des condyles:")
            box.operator("omfs.condyle_prepare", icon='PLAY')
        box.operator("omfs.intermediate_measure", icon='DRIVER_DISTANCE')
        measured = intermediate.measured(scene)
        if measured:
            row = box.row()
            row.alert = props.overlapping
            row.label(text=measured, icon='ERROR' if props.overlapping else 'CHECKMARK')
        box = layout.box()
        box.label(text="2. Splint", icon='MOD_THICKNESS')
        draw_text(box, context, "Dans « Object creator: Splint / Chape » (Intermédiaire): points de couverture, bloc, "
                                "solidifier.")
        layout.operator("omfs.intermediate_leave", icon='LOOP_BACK')


class OMFS_PT_cephalometry(bpy.types.Panel):
    """SNA, SNB, ANB, maxillary occlusal plane and the displacement of each point, live while the Le Fort and the
    mandible move (cephalometry.py)."""
    bl_label = "Céphalométrie du plan"
    bl_idname = "OMFS_PT_cephalometry"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return OMFS_PT_ortho_osteotomy.poll(context)

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene.omfs_lefort, "show_table")
        rows = cephalometry.report(scene)
        if rows is None:
            layout.label(text="Construisez d'abord le référentiel", icon='ERROR')
            return
        box = layout.box()
        box.label(text="Mesures (°), de profil", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        grid = box.grid_flow(columns=4, even_columns=False, align=True)
        for text in ("", "Préop", "Planifié", "Delta"):
            grid.label(text=text)
        for label, before, after in rows:
            grid.label(text=label)
            grid.label(text="—" if before is None else f"{before:.1f}")
            grid.label(text="—" if after is None else f"{after:.1f}")
            grid.label(text="—" if before is None or after is None else signed(after - before))
        lacking = cephalometry.missing(scene)
        if lacking:
            draw_text(box, context, "À placer (Landmarks) : " + ", ".join(lacking))
        draw_text(box, context, "ANB < 0 : classe III. Plan occlusal (milieu incisif + cuspides prémolaires) / "
                                "Frankfort, + : descend vers l'avant. Cant, + : gauche plus haut.")

        moved = cephalometry.displacements(scene)
        box = layout.box()
        box.label(text="Déplacement des points (mm)", icon='EMPTY_SINGLE_ARROW')
        if not moved:
            draw_text(box, context, "Placez les points du maxillaire et de la mandibule (Landmarks).")
            return
        group = None
        for name_group, name, values in moved:
            if name_group != group:
                group = name_group
                box.label(text=group + (" (depuis sa position au CBCT)" if group == "Mandibule" else ""))
                grid = box.grid_flow(columns=4, even_columns=False, align=True)
                for text in ("", "G / D", "Ant / Post", "Haut / Bas"):
                    grid.label(text=text)
            grid.label(text=name)
            for cell in cephalometry.words(*values):
                grid.label(text=cell)


classes = (OMFS_PT_ortho_osteotomy, OMFS_PT_lefort_movement, OMFS_PT_condyle, OMFS_PT_intermediate, OMFS_PT_cephalometry)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
