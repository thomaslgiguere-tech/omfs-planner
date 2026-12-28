"""Sidebar tab "OMFS" in the 3D viewport (press N to show the sidebar)."""

import textwrap
import time

import bpy
from mathutils import Vector

from . import analysis, crown_fusion, cylinders, distance_map, pins, guide_workshop, landmarks, installation, measure, model_base, new_case, screws, locking, movement, occlusion, occlusion_prepare, occlusion_segments, occlusion_seating, opening_relief, osteotomy, params, reference_frame, registration, roles, section, section_contours, snapshot, splint, splint_holes, text_labels, tooth_bone, view


def draw_text(layout, context, text):
    """Labels don't wrap in Blender: cut the text to the sidebar width."""
    chars = max(20, int(context.region.width / (6.5 * context.preferences.system.ui_scale)))
    col = layout.column(align=True)
    col.scale_y = 0.8
    for paragraph in text.split("\n"):
        for line in textwrap.wrap(paragraph, chars) or [""]:
            col.label(text=line)


def tool_button(layout, tool_id, text=None):
    t = guide_workshop.TOOLS[tool_id]
    if t.operator:   # own operator, so its settings show in Adjust Last Operation (F9)
        layout.operator(t.operator, text=t.label if text is None else text, icon=t.icon)
    else:
        layout.operator("omfs.guide_tool", text=t.label if text is None else text, icon=t.icon).tool = tool_id


class OMFS_PT_case(bpy.types.Panel):
    bl_label = "Nouveau cas"
    bl_idname = "OMFS_PT_case"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    def draw(self, context):
        layout = self.layout
        draw_new_case(context, layout)
        col = layout.column(align=True)
        col.label(text="Autres imports")
        col.operator("omfs.import_case", text="Dossier de maillages (STL déjà segmentés)", icon='IMPORT')
        col.operator("omfs.setup_scene", icon='SETTINGS')

        meshes = [obj for obj in context.scene.objects
                  if obj.type == 'MESH' and obj.omfs.role not in roles.NOT_SURFACES]
        if not meshes:
            return
        box = layout.box()
        for obj in meshes:
            row = box.row(align=True)
            row.label(text=obj.name)
            row.prop(obj.omfs, "role", text="")
            locked = locking.is_locked(obj)
            op = row.operator("omfs.toggle_lock", text="", icon='LOCKED' if locked else 'UNLOCKED',
                              depress=locked)
            op.object_name = obj.name


class OMFS_PT_view(bpy.types.Panel):
    bl_label = "View"
    bl_idname = "OMFS_PT_view"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    def draw(self, context):
        layout = self.layout
        grid = layout.grid_flow(columns=2, align=True)
        for view_id, label, _axis in view.VIEWS:
            grid.operator("omfs.view", text=label).view = view_id
        layout.operator("view3d.view_all", text="Frame All", icon='ZOOM_ALL')
        col = layout.column(align=True)
        col.label(text=f"{view.CENTRE_KEY}: centre on point under mouse", icon='INFO')
        col.label(text="Navigate tool: drag orbit, Shift + drag pan", icon='BLANK1')
        layout.operator("wm.tool_set_by_id", text="Navigate Tool", icon='ORIENTATION_VIEW').name = "omfs.navigate"
        if not view.navigation_preferences_ok(context.preferences):
            layout.operator("omfs.navigation_preferences", icon='PREFERENCES')


class OMFS_PT_section(bpy.types.Panel):
    bl_label = "Section & Analysis"
    bl_idname = "OMFS_PT_section"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw_header(self, context):
        self.layout.prop(context.scene.omfs_section, "enabled", text="")

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = scene.omfs_section
        box = layout.box()
        box.active = props.enabled
        box.label(text="Section plane", icon='MOD_MIRROR')
        box.row().prop(props, "orientation", expand=True)
        if props.orientation == 'CUSTOM':
            box.prop(props, "custom", text="")
        elif reference_frame.find_frame(scene):
            box.prop(props, "use_frame")
        else:
            box.label(text="Scanner axes (no reference frame yet)", icon='INFO')
        if section.plane_matrix(scene) is None:
            box.label(text="Pick the plane object", icon='ERROR')
            return
        row = box.row(align=True)
        row.prop(props, "offset")
        row.operator("omfs.section_centre", text="", icon='PIVOT_MEDIAN')
        box.prop(props, "thickness")
        row = box.row(align=True)
        row.prop(props, "slab_only", toggle=True, icon='MOD_BEVEL')
        row.prop(props, "show_plane", toggle=True, icon='HIDE_OFF' if props.show_plane else 'HIDE_ON')
        row = box.row(align=True)
        row.operator("omfs.section_view", icon='VIEW_ORTHO')
        row.prop(props, "flip_view", toggle=True, icon='ARROW_LEFTRIGHT')

        box = layout.box()
        box.active = props.enabled
        box.label(text="Section contours", icon='MOD_OUTLINE')
        row = box.row(align=True)
        row.prop(props, "show_contours", toggle=True)
        sub = row.row(align=True)
        sub.active = props.slab_only   # a cap is only visible once the slab hides what covers it
        sub.prop(props, "show_caps", toggle=True)
        row.prop(props, "show_overlap", toggle=True)
        if props.show_overlap and props.enabled:
            plane = section.active_plane(scene)
            pairs = section_contours.overlaps(scene, plane, context.view_layer.depsgraph) if plane else []
            col = box.column(align=True)
            for name_a, name_b, _rows, area in pairs:
                row = col.row()
                row.alert = True
                row.label(text=f"{name_a} × {name_b}: {area:.1f} mm²", icon='ERROR')
            if not pairs:
                col.label(text="No overlap on the section", icon='CHECKMARK')

        box = layout.box()   # measurements and snapshot also work with the section off
        row = box.row(align=True)
        row.label(text="Mesures", icon='DRIVER_DISTANCE')
        if scene.omfs_measures:
            row.prop(scene, "omfs_measure_show", text="", icon='HIDE_OFF' if scene.omfs_measure_show else 'HIDE_ON')
            row.operator("omfs.delete_measure", text="", icon='TRASH').index = -1
        box.operator("omfs.measure", text="Mesurer (cliquer-glisser)", icon='DRIVER_DISTANCE')
        col = box.column(align=True)
        for i, m in enumerate(scene.omfs_measures):
            row = col.row(align=True)
            row.label(text=f"{i + 1}.  {measure.distance(m):.2f} mm")
            row.operator("omfs.delete_measure", text="", icon='X').index = i

        box = layout.box()
        box.label(text="Snapshot", icon='IMAGE_DATA')
        sub = box.row()
        sub.active = props.enabled
        sub.prop(props, "show_caption", toggle=True, icon='FONT_DATA')
        box.prop(props, "snapshot_dir", text="")
        problem = snapshot.folder_problem(props.snapshot_dir)
        row = box.row()
        row.enabled = problem is None
        row.operator("omfs.section_snapshot", icon='RENDER_STILL')
        if problem and props.snapshot_dir:
            warn = box.column()
            warn.alert = True
            draw_text(warn, context, problem)

        box = layout.box()
        box.label(text="Intersection volume (3D)", icon='MOD_BOOLEAN')
        overlay = analysis.find_intersection(scene)
        col = box.column(align=True)
        col.enabled = overlay is None
        col.prop(props, "inter_a")
        col.prop(props, "inter_b")
        box.operator("omfs.show_intersection", text="Remove Intersection" if overlay else "Show Intersection",
                     icon='X' if overlay else 'MOD_BOOLEAN', depress=overlay is not None)
        if overlay and analysis.is_snapshot(overlay):
            if analysis.snapshot_stale(overlay):
                box.operator("omfs.refresh_intersection", text="Moved: Refresh (a few seconds)", icon='ERROR')
            else:
                box.label(text="Snapshot (mesh with open edges): Exact solver", icon='INFO')
        measured = analysis.cached_volume(overlay) if overlay else None
        if measured:
            volume, closed = measured
            row = box.row()
            row.alert = volume > 0
            row.label(text=f"Common volume: {volume:.1f} mm³", icon='ERROR' if volume > 0 else 'CHECKMARK')
            if not closed:
                box.label(text="Result not closed: volume approximate", icon='INFO')

        box = layout.box()
        box.label(text="Distance map", icon='DRIVER_DISTANCE')
        source, _mod = distance_map.find_map(scene)
        col = box.column(align=True)
        col.enabled = source is None
        col.prop(props, "dist_source")
        col.prop(props, "dist_target")
        col = box.column(align=True)
        col.prop(props, "dist_red")
        col.prop(props, "dist_yellow")
        box.operator("omfs.distance_map", text="Remove Distance Map" if source else "Show Distance Map",
                     icon='X' if source else 'DRIVER_DISTANCE', depress=source is not None)
        found = distance_map.cached_closest(source) if source else None
        if found:
            d = found[0]
            row = box.row(align=True)
            row.alert = d < props.dist_red
            row.label(text=f"Minimum: {d:.2f} mm" if d >= 0 else f"Inside the target: {-d:.2f} mm deep",
                      icon='ERROR' if d < props.dist_red else 'CHECKMARK')
            row.prop(props, "dist_marker", text="", icon='EMPTY_SINGLE_ARROW')
            leg = box.column(align=True)
            leg.scale_y = 0.8
            for icon, text in distance_map.legend(props):
                leg.label(text=text, icon=icon)


def _elapsed(seconds):
    minutes, seconds = divmod(int(max(0.0, seconds)), 60)
    return f"{minutes} min {seconds:02d} s"


def draw_ai_landmarks_status(layout, context):
    """One line on the AI landmarks job: running (time, last log line, Stop), ready, failed."""
    case = context.scene.omfs_case
    if new_case.landmarks_running():
        row = layout.row()
        row.label(text=f"Repères IA en cours · {_elapsed(time.time() - case.lm_started)}", icon='SORTTIME')
        row.operator("omfs.cancel_ai_landmarks", text="", icon='CANCEL')
        if case.lm_message:
            draw_text(layout, context, case.lm_message)
    elif case.lm_status == 'WAITING':
        layout.label(text="Repères IA : juste après la segmentation", icon='TIME')
    elif new_case.landmarks_ready(context.scene) is not None:
        layout.label(text="Repères IA prêts : panneau Landmarks", icon='CHECKMARK')
    elif case.lm_status == 'FAILED' and case.lm_message:
        col = layout.column()
        col.alert = True
        draw_text(col, context, "Repères IA : " + case.lm_message)


def draw_anatomy_status(layout, context):
    """Skin, airway, vertebrae by AI (AMASSS): waiting, running, ready (Import), imported (airway volume), failed."""
    from . import anatomy
    props = context.scene.omfs_anatomy
    if anatomy.running():
        row = layout.row()
        row.label(text=f"Peau et voies aériennes (IA) en cours · {_elapsed(time.time() - props.started)}", icon='SORTTIME')
        row.operator("omfs.anatomy_cancel", text="", icon='CANCEL')
        if props.message:
            draw_text(layout, context, props.message)
    elif props.status == 'WAITING':
        layout.label(text="Peau et voies aériennes (IA) : après les repères", icon='TIME')
    elif anatomy.ready(context.scene) is not None:
        done = anatomy.imported(context.scene)
        row = layout.row()
        row.scale_y = 1.2 if not done else 1.0
        if done:
            row.operator("omfs.anatomy_import", icon='IMPORT', text="Réimporter peau et voies aériennes")
        else:
            row.operator("omfs.anatomy_import", icon='IMPORT')
        if anatomy.read(anatomy.ready(context.scene)).get("peau_coupee"):
            col = layout.column()
            col.alert = True
            draw_text(col, context, "Peau coupée par le champ du CBCT (souvent le nez) : le profil prédit y "
                                    "manque.")
        volume = anatomy.airway_volume(context.scene)
        if volume is not None:
            layout.label(text=f"Voies aériennes (pharynx) : {volume:.1f} cm³", icon='MOD_FLUID')
    elif props.status == 'FAILED' and props.message:
        col = layout.column()
        col.alert = True
        draw_text(col, context, "Peau et voies aériennes (IA) : " + props.message)


def file_row(layout, case, field, label, folder=True):
    """A path field, then its buttons: the file itself (stacked sheets), and the folder that holds it."""
    row = layout.row(align=True)
    row.prop(case, field, text=label)
    op = row.operator("omfs.case_pick", text="", icon='DOCUMENTS')
    op.field, op.folder = field, False
    if folder:
        op = row.operator("omfs.case_pick", text="", icon='FILE_FOLDER')
        op.field, op.folder = field, True


def draw_new_case(context, layout):
    """Nouveau cas: CBCT and/or Segmentator's results, scans -> Démarrer; then the progress and the next steps."""
    from pathlib import Path
    from . import anatomy, volume_scene
    case = context.scene.omfs_case
    box = layout.box()
    col = box.column(align=True)
    file_row(col, case, "cbct", "CBCT")
    file_row(col, case, "segmentation_file", "Segmentation")
    col.separator()
    col.label(text="Empreintes optiques des arcades (facultatives)")
    file_row(col, case, "upper_file", "Haut", folder=False)
    file_row(col, case, "lower_file", "Bas", folder=False)
    col.separator()
    col.label(text="Résultats de Segmentator (facultatifs)")
    file_row(col, case, "skin_file", "Peau (STL)")
    file_row(col, case, "landmarks_file", "Repères (JSON)")

    hounsfield = new_case.by_hounsfield(case)
    given = bool(case.segmentation_file) and not hounsfield
    if not given and not hounsfield:
        box.row().prop(case, "mode", expand=True)
    if case.cbct:
        box.prop(case, "open_slices")
    if case.cbct and not case.landmarks_file:
        row = box.row()
        lm_problem = new_case.landmark_tool_problem()
        row.enabled = lm_problem is None
        row.prop(case, "ai_landmarks", text="Repères par IA" if lm_problem is None else "Repères par IA (non installés)")
    if case.cbct and not case.skin_file:
        row = box.row()
        an_problem = anatomy.tool_problem()
        row.enabled = an_problem is None
        row.prop(context.scene.omfs_anatomy, "enabled",
                 text="Peau et voies aériennes par IA" + ("" if an_problem is None else " (non installé)"))
    if not given and not hounsfield and new_case.tool_problem():
        missing = box.column()
        if installation.installing():
            text, percent, _last = installation.install_progress()
            missing.label(text=text, icon='SORTTIME')
            if percent is not None:
                missing.progress(factor=percent / 100.0, text=f"{percent} %")
        else:
            missing.alert = True
            draw_text(missing, context, "La segmentation par IA n'est pas encore installée sur cet ordinateur (une "
                                        "seule fois, ~1 Go). En attendant : une segmentation de Segmentator, le tri "
                                        "par unités Hounsfield, ou Autres imports > dossier de STL segmentés.")
            missing.alert = False
            missing.operator("omfs.install_missing", icon='IMPORT')
    if case.cbct or not case.segmentation_file:
        box.prop(case, "hounsfield")
        if hounsfield and case.segmentation_file:
            box.label(text="La segmentation ci-dessus ne sera pas utilisée", icon='INFO')
    row = box.row()
    row.scale_y = 1.5
    row.enabled = not new_case.running()
    row.operator("omfs.new_case", icon='PLAY', text="Importer" if given else "Démarrer")
    box.operator("omfs.case_refresh", icon='FILE_REFRESH')
    if volume_scene.volume_scene() is not None:
        box.operator("omfs.volume_show", icon='RESTRICT_VIEW_OFF')
    if case.status != 'NONE' and new_case.missing_scans(context.scene):
        box.operator("omfs.case_import_scans", icon='IMPORT')

    if case.status == 'NONE' and not case.upper and not case.lower:
        return
    status = box.column()
    if new_case.running():
        status.label(text=f"Segmentation en cours · {_elapsed(time.time() - case.started)}", icon='SORTTIME')
        if case.message:
            draw_text(status, context, case.message)
        status.operator("omfs.case_cancel", icon='CANCEL')
    elif case.status == 'RUNNING':          # Blender was restarted while it ran: the file tells
        if case.result and Path(case.result).exists():
            status.operator("omfs.case_open_segmentation", icon='FILE_VOLUME')
        else:
            draw_text(status, context, "Segmentation lancée avant le redémarrage de Blender : encore en cours ou "
                                       "interrompue. Démarrer la relance (ou reprend le résultat s'il est prêt).")
    elif case.status == 'READY':
        row = status.row()
        row.scale_y = 1.3
        row.operator("omfs.case_open_segmentation", icon='FILE_VOLUME')
    elif case.status == 'FAILED':
        status.alert = True
        status.label(text="Segmentation interrompue", icon='ERROR')
        if case.message:
            draw_text(status, context, case.message)
    draw_ai_landmarks_status(status, context)
    draw_anatomy_status(status, context)
    if new_case.slices_loading():
        status.label(text="Coupes : lecture du CBCT…", icon='SORTTIME')
    elif case.slices_message:
        col = status.column()
        col.alert = True
        draw_text(col, context, "Coupes : " + case.slices_message)
    steps = box.column(align=True)
    for done, text in new_case.next_steps(context.scene):
        steps.label(text=text, icon='CHECKBOX_HLT' if done else 'CHECKBOX_DEHLT')



class OMFS_PT_registration(bpy.types.Panel):
    bl_label = "Teeth Registration"
    bl_idname = "OMFS_PT_registration"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        scans = [o for o in context.scene.objects if o.type == 'MESH' and o.omfs.role == 'SCAN']
        if not scans:
            layout.label(text="Aucune empreinte optique dans ce cas")
            return
        for scan in scans:
            self.draw_scan(context, layout.box(), scan)

    def draw_scan(self, context, box, scan):
        props = scan.omfs_reg
        name = scan.name
        box.label(text=name, icon='MESH_DATA')
        if occlusion.is_block(scan.parent) and occlusion.movement_summary(context.scene, scan.parent):
            col = box.column()
            col.alert = True
            draw_text(col, context, f"{scan.parent.name} déplacé : Retour préop (Assise de l'occlusion) "
                                    "avant de recaler, sinon le recalage mélange pré et postop.")
        if props.frozen:
            self.draw_frozen(box, props, name)
            return
        col = box.column(align=True)
        col.prop(props, "target")
        col.prop(props, "bone")

        box.label(text="1. Point pairs (3 or more)")
        pairs = registration.point_pairs(context.scene, scan)
        col = box.column(align=True)
        for scan_point, _cbct_point in pairs:
            number = int(scan_point.omfs.landmark[5:])
            row = col.row(align=True)
            row.label(text=f"Pair {number}", icon='CHECKMARK')
            op = row.operator("omfs.delete_point_pair", text="", icon='X')
            op.scan_name, op.number = name, number
        for number in registration.lone_points(context.scene, scan):
            row = col.row(align=True)
            row.alert = True
            row.label(text=f"Point {number} sans son partenaire", icon='ERROR')
            op = row.operator("omfs.delete_point_pair", text="", icon='X')
            op.scan_name, op.number = name, number
        col.operator("omfs.add_point_pair", icon='ADD').scan_name = name
        row = box.row()
        row.enabled = len(pairs) >= 3
        row.operator("omfs.align_points", icon='SNAP_ON').scan_name = name
        if props.points_rms >= 0:
            box.label(text=f"Points RMS: {props.points_rms:.2f} mm")
        if pairs:
            visible = registration.points_visible(context.scene, scan)
            op = box.operator("omfs.toggle_point_pairs", text="Hide Point Pairs" if visible else "Show Point Pairs",
                              icon='HIDE_OFF' if visible else 'HIDE_ON')
            op.scan_name = name

        box.label(text="2. Crowns used (gingiva excluded)")
        col = box.column(align=True)
        col.operator("omfs.suggest_crowns", icon='AUTO').scan_name = name
        row = col.row(align=True)
        op = row.operator("omfs.paint_crowns", text="Paint: use", icon='BRUSH_DATA')
        op.scan_name, op.include = name, True
        op = row.operator("omfs.paint_crowns", text="Paint: ignore", icon='BRUSH_DATA')
        op.scan_name, op.include = name, False
        if context.mode == 'PAINT_WEIGHT':
            col.operator("omfs.finish_painting", icon='CHECKMARK').scan_name = name
        if props.crown_count:
            box.label(text=f"{props.crown_count} crown vertices")

        box.label(text="3. Refine on the crowns")
        box.operator("omfs.refine_icp", icon='PIVOT_BOUNDBOX').scan_name = name
        if props.rms >= 0:
            res = box.column(align=True)
            warn = max(props.mean, props.rms) > params.REG_WARN_ERROR
            res.alert = warn
            res.label(text=f"Mean {props.mean:.2f} mm   RMS {props.rms:.2f} mm",
                      icon='ERROR' if warn else 'CHECKMARK')
            res.label(text=f"95% of crown points within {props.p95:.2f} mm")
            box.operator("omfs.toggle_distance_map", icon='COLOR')
        box.operator("omfs.reset_scan", icon='LOOP_BACK').scan_name = name

        box.label(text="4. Position zéro")
        row = box.row()
        row.enabled = props.rms >= 0 or props.points_rms >= 0
        row.operator("omfs.freeze_scan", icon='FREEZE').scan_name = name

    def draw_frozen(self, box, props, name):
        col = box.column(align=True)
        col.label(text="Position dentaire initiale cannée (position zéro)", icon='FREEZE')
        col.label(text=f"Sur {props.target.name if props.target else 'les dents du CBCT'}")
        if props.rms >= 0:
            col.label(text=f"Mean {props.mean:.2f} mm   RMS {props.rms:.2f} mm")
        col = box.column(align=True)
        col.operator("omfs.reset_scan", text="Retour à la position zéro", icon='LOOP_BACK').scan_name = name
        if props.rms >= 0:
            col.operator("omfs.toggle_distance_map", icon='COLOR')
        col.operator("omfs.unfreeze_scan", icon='UNLOCKED').scan_name = name

        box.label(text="5. Couronnes des dents CBCT")
        teeth = props.target
        fused = crown_fusion.is_fused(teeth) and teeth.omfs_fusion.scan == bpy.data.objects.get(name)
        col = box.column(align=True)
        col.enabled = teeth is not None
        col.operator("omfs.fuse_crowns", text="Refaire (couronnes CBCT)" if fused else "Modifier la géométrie des dents CBCT",
                     icon='MOD_SHRINKWRAP').scan_name = name
        if fused:
            f = teeth.omfs_fusion
            res = box.column(align=True)
            res.label(text=f"{teeth.name} : couronnes du scan", icon='CHECKMARK')
            if f.exact_faces:
                res.label(text=f"{f.exact_faces} triangles du scan, identiques", icon='CHECKMARK')
            elif f.exact_note:
                res.label(text=f"Couronnes projetées seulement : {f.exact_note}", icon='ERROR')
            res.label(text=f"Écart moyen {f.mean:.3f} mm   95 % sous {f.p95:.3f} mm")
            row = box.row(align=True)
            row.operator("omfs.restore_cbct_teeth", icon='LOOP_BACK').teeth_name = teeth.name
            scan = bpy.data.objects.get(name)
            hidden = scan.hide_get()
            row.operator("omfs.toggle_scan", text="Montrer l'empreinte" if hidden else "Cacher l'empreinte",
                         icon='HIDE_ON' if hidden else 'HIDE_OFF').scan_name = name


class OMFS_PT_landmarks(bpy.types.Panel):
    bl_label = "Landmarks"
    bl_idname = "OMFS_PT_landmarks"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.label(text="Repères par IA", icon='OUTLINER_OB_POINTCLOUD')
        draw_ai_landmarks_status(box, context)
        row = box.row(align=True)
        row.scale_y = 1.3
        op = row.operator("omfs.case_pick", text="Importer des repères (JSON)…", icon='DOCUMENTS')
        op.field, op.folder = 'landmarks_file', False
        row = box.row(align=True)
        if new_case.landmarks_ready(context.scene) is not None:
            row.scale_y = 1.3
            row.operator("omfs.show_ai_landmarks", icon='HIDE_OFF')
            row.operator("omfs.run_ai_landmarks", text="", icon='FILE_REFRESH')
        elif not new_case.landmarks_running():
            row.operator("omfs.run_ai_landmarks", icon='PLAY')
        to_check = landmarks.ai_to_check(context.scene)
        if to_check:
            box.label(text=f"{len(to_check)} repères IA à vérifier (orange) : Redo pour corriger", icon='INFO')
        from . import slice_viewer
        slices_open = slice_viewer.S.volume is not None
        if slices_open:
            box.label(text="Coupes ouvertes : Place, puis clic sur une coupe (à sa profondeur)", icon='INFO')
        group = None
        for landmark_id, name, _description, lm_group in landmarks.LANDMARKS:
            if lm_group != group:
                group = lm_group
                col = layout.box().column(align=True)
                col.label(text=group)
            obj = landmarks.find(context.scene, landmark_id)
            row = col.row(align=True)
            row.label(text=name, icon='CHECKMARK' if obj else 'BLANK1')
            op = row.operator("omfs.place_landmark", text="Redo" if obj else "Place",
                              icon='RESTRICT_SELECT_OFF')
            op.landmark_id = landmark_id
            if obj:
                if slices_open:
                    row.operator("omfs.slices_goto", text="", icon='ZOOM_SELECTED').landmark_id = landmark_id
                row.operator("omfs.delete_landmark", text="", icon='X').landmark_id = landmark_id
        if landmarks.all_landmarks(context.scene):
            visible = landmarks.landmarks_visible(context.scene)
            layout.operator("omfs.toggle_landmarks", text="Hide Landmarks" if visible else "Show Landmarks",
                            icon='HIDE_OFF' if visible else 'HIDE_ON')


class OMFS_PT_reference_frame(bpy.types.Panel):
    bl_label = "Reference Frame"
    bl_idname = "OMFS_PT_reference_frame"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    def draw(self, context):
        layout = self.layout
        missing = reference_frame.missing_landmarks(context.scene)
        frame = reference_frame.find_frame(context.scene)
        if missing:
            col = layout.column(align=True)
            col.label(text="Place first:", icon='ERROR')
            for lm in missing:
                col.label(text=landmarks.BY_ID[lm][1], icon='BLANK1')
            return
        layout.operator("omfs.build_reference_frame", text="Update Frame" if frame else "Build Frame",
                        icon='ORIENTATION_GLOBAL')
        if frame is None:
            return
        visible = reference_frame.planes_visible(frame)
        layout.operator("omfs.toggle_reference_planes", text="Hide Planes" if visible else "Show Planes",
                        icon='HIDE_OFF' if visible else 'HIDE_ON')
        col = layout.column(align=True)
        col.label(text="Positive: left, anterior, up")
        col.label(text="Origin: nasion on Frankfort")


class OMFS_PT_osteotomy(bpy.types.Panel):
    bl_label = "Osteotomy"
    bl_idname = "OMFS_PT_osteotomy"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if osteotomy.anchor_matrix(scene) is None:
            layout.label(text="Build the frame and place both mental foramina", icon='ERROR')
            return
        cut = osteotomy.find_cut(scene)
        if cut is None:
            layout.operator("omfs.add_cut", icon='MOD_BOOLEAN')
            return
        visible = osteotomy.cut_helpers_visible(scene)
        layout.operator("omfs.toggle_cut_helpers",
                        text="Hide Cut Plane & Stars" if visible else "Show Cut Plane & Stars",
                        icon='HIDE_OFF' if visible else 'HIDE_ON')
        if not osteotomy.anchor_is_current(scene, cut):
            layout.operator("omfs.update_cut", text="Frame or foramina changed: Update Cut", icon='ERROR')

        props = cut.omfs_cut
        col = layout.column(align=True)
        col.prop(props, "source")
        if not props.applied_state:
            col.prop(props, "see_through", icon='MOD_WIREFRAME')
        col.separator()
        col.prop(props, "below_foramina")
        col.prop(props, "profile_angle")
        col.prop(props, "frontal_angle")
        col.prop(props, "extent_r")
        col.prop(props, "extent_l")

        box = layout.box()
        box.label(text="Distance above the cut", icon='DRIVER_DISTANCE')
        for label, distance, margin in osteotomy.cached_safety_rows(scene, cut):
            row = box.row()
            if distance is None:
                row.label(text=label)
                row.label(text="not in cut extent")
                continue
            row.alert = distance < margin
            row.label(text=label, icon='ERROR' if distance < margin else 'CHECKMARK')
            row.label(text="CROSSES THE CUT" if distance < 0 else f"{distance:.1f} mm")

        if props.source is None:
            return
        applied = props.applied_state
        if not applied:
            layout.operator("omfs.apply_cut", icon='MOD_BOOLEAN')
        elif applied != repr(osteotomy.state(props)):
            layout.operator("omfs.apply_cut", text="Cut changed: Re-apply", icon='ERROR')
        else:
            layout.operator("omfs.apply_cut", text="Re-apply Cut", icon='FILE_REFRESH')


def draw_soft_tissue(layout, context):
    """Soft tissue that follows the moved segments: bind, predicted on / off, pre-op profile."""
    from . import soft_tissue
    scene = context.scene
    skin = soft_tissue.skin_of(scene)
    box = layout.box()
    box.label(text="Tissus mous (profil)", icon='USER')
    if skin is None:
        box.label(text="Pas de peau : Case > Importer peau et voies aériennes", icon='INFO')
        return
    if not soft_tissue.is_bound(skin):
        box.operator("omfs.soft_bind", icon='LINKED')
        return
    row = box.row(align=True)
    row.prop(scene.omfs_soft, "predicted", toggle=True, icon='HIDE_OFF')
    row.prop(scene.omfs_soft, "preop", toggle=True, icon='GHOST_ENABLED')
    box.operator("omfs.soft_profile", icon='VIEW_ORTHO')
    box.operator("omfs.soft_bind", text="Relier de nouveau (segment recoupé)", icon='FILE_REFRESH')


def draw_segment_header(layout, scene, obj):
    """Lock, back to pre-op, and the drag handles (on this segment, or a button to bring them here)."""
    props = obj.omfs_move
    row = layout.row(align=True)
    row.prop(props, "locked", toggle=True, icon='LOCKED' if props.locked else 'UNLOCKED')
    row.operator("omfs.segment_preop", icon='LOOP_BACK').segment_name = obj.name
    if movement.active_segment(scene) != obj:
        layout.operator("omfs.segment_handles", icon='ORIENTATION_GIMBAL').segment_name = obj.name


class OMFS_PT_movement(bpy.types.Panel):
    bl_label = "Mouvement du segment"
    bl_idname = "OMFS_PT_movement"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if reference_frame.find_frame(scene) is None:
            layout.label(text="Build the reference frame first", icon='ERROR')
            return
        obj = movement.segment_of(scene, 'GENIO')
        if obj is None:
            layout.label(text="Apply the cut first (Osteotomy)", icon='INFO')
            return
        draw_soft_tissue(layout, context)
        if len(movement.segments(scene, 'GENIO')) > 1:
            layout.prop(scene.omfs_movement, "segment", text="")
        layout.label(text=obj.name, icon='MESH_DATA')
        props = obj.omfs_move
        if not props.has_preop:
            layout.label(text="No pre-op pose: re-apply the cut", icon='ERROR')
            return

        draw_segment_header(layout, scene, obj)

        layout.prop(props, "axes")
        if props.axes == 'CUT' and movement.cut_axes(scene, obj) is None:
            layout.label(text="No osteotomy plane: reference frame axes", icon='ERROR')
        col = layout.column(align=True)
        col.label(text="Translation of the pivot (mm)")
        col.prop(props, "anterior")
        col.prop(props, "up")
        col.prop(props, "left")
        col = layout.column(align=True)
        col.label(text="Rotation about the pivot")
        col.prop(props, "pitch", text="Pitch (+ front up)")
        col.prop(props, "roll", text="Roll (+ left up)")
        col.prop(props, "yaw", text="Yaw (+ front to left)")
        layout.prop(props, "pivot_kind")

        rows = movement.tracked_rows(scene, obj)
        if not rows:
            layout.label(text="Place the pogonion and menton to follow them", icon='INFO')
        on_cut = movement.axes(scene, obj) != movement.frame_axes(scene)
        facial = movement.tracked_rows(scene, obj, movement.frame_axes(scene)) if on_cut else rows
        for (name, _point, d), (_n, _p, d_facial) in zip(rows, facial):
            box = layout.box()
            box.label(text=f"{name}: {Vector(d).length:.1f} mm net", icon='EMPTY_SINGLE_ARROW')
            col = box.column(align=True)
            if on_cut:
                col.label(text="On the osteotomy plane:")
            for text in movement.describe(*d):
                col.label(text=text)
            if on_cut:   # what it means on the face (Frankfort, midsagittal, coronal)
                col.separator()
                col.label(text="In the reference frame:")
                for text in movement.describe(*d_facial):
                    col.label(text=text)
        layout.prop(props, "show_labels")

        guide = guide_workshop.target_guide(context)
        box = layout.box()
        box.label(text=f"Guide de coupe: {guide.name}" if guide else "Pas encore de guide", icon='MOD_SHRINKWRAP')
        box.enabled = guide is not None
        box.operator("omfs.guide_follow_segment", icon='CON_FOLLOWPATH')
        if guide is not None and movement.guide_moved(guide):
            row = box.row()
            row.label(text="Déplacé (re-cliquez après un nouveau mouvement)", icon='INFO')
            row.operator("omfs.guide_preop", text="", icon='LOOP_BACK')


class OMFS_PT_occlusion(bpy.types.Panel):
    bl_label = "Assise de l'occlusion"
    bl_idname = "OMFS_PT_occlusion"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        props = context.scene.omfs_occlusion
        box = layout.box()
        box.label(text="Empreintes optiques", icon='MESH_DATA')
        if not any(o.type == 'MESH' and o.omfs.role == 'SCAN' for o in context.scene.objects):
            warn = box.column()
            warn.alert = True
            draw_text(warn, context, "Aucun objet de rôle Empreinte : réglez le rôle des empreintes sur Empreinte dans "
                                     "le panneau Case (ou importez avec Import Case).")
        col = box.column(align=True)
        col.prop(props, "upper")
        col.prop(props, "lower")
        if (props.upper is None or props.lower is None) and context.scene.omfs_case.upper is not None:
            col.operator("omfs.case_arches", icon='MESH_DATA')
        if props.upper is not None and props.lower is not None:
            col = box.column(align=True)
            col.operator("omfs.prepare_arches", icon='MOD_EDGESPLIT')
            row = col.row(align=True)
            if occlusion_prepare.is_isolated(context.scene):
                row.operator("omfs.show_hidden", icon='HIDE_OFF')
            if any(a.omfs_untrimmed is not None for a in occlusion_prepare.arches(context.scene)):
                row.operator("omfs.restore_borders", icon='LOOP_BACK')
            # one sequence for every case: the arch seated in one piece, then cut into segments only if wanted
            split = occlusion_segments.is_split(context.scene)
            if not split:
                self.draw_preposition(context, layout.box(), props)
            ready = occlusion_seating.arches_ready(context.scene)
            if ready:
                box = layout.box()
                self.draw_seating(context, box, props, split)
                if not split:
                    self.draw_overlap(context, box, props)
            self.draw_segmental(context, layout.box(), props)
            if ready and split:   # after the segments: what they are checked with
                self.draw_overlap(context, layout.box(), props)
        if occlusion_seating.arches_ready(context.scene):
            from . import occlusion_record
            row = layout.row(align=True)
            row.scale_y = 1.3
            done = occlusion_record.saved(context.scene) is not None
            row.operator("omfs.validate_occlusion", icon='CHECKMARK' if done else 'PINNED',
                         text="Occlusion validée : revalider" if done else "Valider l'occlusion")

    def draw_seating(self, context, box, props, split):
        scene = context.scene
        box.label(text="Étape 1 : asseoir en un morceau", icon='CHECKMARK' if split else 'SNAP_FACE')
        if split:
            draw_text(box, context, "L'arcade est en segments. « Recoller » (étape 2) pour reprendre l'assise en un morceau.")
            return
        if props.upper.omfs_reg.rms < 0:
            warn = box.column()
            warn.alert = True
            draw_text(warn, context, "Arcade du haut non recalée sur le CBCT : l'assise la pose sur le bas, mais "
                                     "son déplacement n'est pas encore celui du maxillaire.")
        row = box.row(align=True)
        row.label(text="Ressorts (3 paires ou plus)")
        if occlusion_seating.occlusion_points(scene):   # one click: points, springs and anterior zone lines
            visible = occlusion_seating.points_visible(scene)
            row.operator("omfs.toggle_occlusion_points", text="", icon='HIDE_OFF' if visible else 'HIDE_ON',
                         depress=visible)
        pairs = occlusion_seating.point_pairs(scene)
        lengths = dict(zip((occlusion_seating.pair_key(up) for up, _low in pairs), occlusion_seating.spring_lengths(scene)))
        col = box.column(align=True)
        for key, label in occlusion_seating.NAMED_SPRINGS:   # canine and midline springs, always listed
            row = col.row(align=True)
            if key in lengths:
                row.label(text=f"{label} : {lengths[key]:.2f} mm", icon='FORCE_FORCE')
                row.operator("omfs.add_occlusion_pair", text="", icon='FILE_REFRESH').key = key
                row.operator("omfs.delete_occlusion_pair", text="", icon='X').key = key
            else:
                row.operator("omfs.add_occlusion_pair", text=f"Ressort {label.lower()}", icon='ADD').key = key
        col.prop(props, "canine_weight")
        col = box.column(align=True)
        for up, _low in pairs:
            key = occlusion_seating.pair_key(up)
            if key.isdigit():
                row = col.row(align=True)
                row.label(text=f"Ressort {key} : {lengths[key]:.2f} mm", icon='FORCE_HARMONIC')
                row.operator("omfs.delete_occlusion_pair", text="", icon='X').key = key
        col.operator("omfs.add_occlusion_pair", icon='ADD')

        box.label(text="Asseoir")
        col = box.column(align=True)
        col.prop(props, "spring_share")
        col.prop(props, "spring_release")
        box.label(text="Chevauchement permis")
        col = box.column(align=True)
        col.prop(props, "tolerance_anterior")
        col.prop(props, "tolerance_posterior")
        if not occlusion_seating.zone_ready(scene):
            warn = box.column()
            warn.alert = True
            draw_text(warn, context, "Sans les deux ressorts canins, la zone antérieure n'existe pas : la limite "
                                     "postérieure s'applique à toute l'arcade.")
        row = box.row(align=True)
        seat = row.row(align=True)
        seat.enabled = len(occlusion_seating.point_pairs(scene)) >= 3
        seat.operator("omfs.seat_occlusion", icon='PLAY')
        row.operator("omfs.seat_occlusion", text="Reprendre d'ici", icon='FORWARD').from_here = True
        block = occlusion.find_block(scene, 'UPPER')
        if block is not None:
            summary = occlusion.movement_summary(scene, block)
            if summary is None:
                box.label(text="Arcade du haut : position de départ", icon='CHECKMARK')
            else:
                (x, y, z), angle, in_frame = summary
                names = ("Gauche", "Avant", "Haut") if in_frame else ("X", "Y", "Z")
                box.label(text="  ".join(f"{n} {v:+.1f}" for n, v in zip(names, (x, y, z))) + f" mm   {angle:.1f}°",
                          icon='ORIENTATION_GLOBAL')
            row = box.row(align=True)
            row.operator("omfs.select_block", text="Ajuster le haut (G / R)", icon='RESTRICT_SELECT_OFF').arch = 'UPPER'
            row.operator("omfs.block_preop", text="Départ", icon='LOOP_BACK').arch = 'UPPER'
            shown = bool(occlusion.ghosts(block))
            box.operator("omfs.toggle_ghost", text="Cacher le fantôme" if shown else "Fantôme de départ",
                         icon='GHOST_ENABLED' if shown else 'GHOST_DISABLED').arch = 'UPPER'

    def draw_overlap(self, context, box, props):
        scene = context.scene
        box.label(text="Chevauchement")
        box.operator("omfs.toggle_overlap_map", text="Cacher la carte" if props.show_map else "Carte de chevauchement",
                     icon='COLOR', depress=props.show_map)
        if props.max_overlap >= 0:
            current = occlusion_seating.map_is_current(scene)
            res = box.column(align=True)
            overlap = props.max_overlap
            res.alert = overlap > params.OCC_OVERLAP_RARE
            if occlusion_seating.zone_ready(scene):
                for text, value, limit in (("Antérieur", props.max_overlap_anterior, props.tolerance_anterior),
                                           ("Postérieur", props.max_overlap_posterior, props.tolerance_posterior)):
                    over = value > limit + params.OCC_LIMIT_MARGIN
                    res.label(text=f"{text} : {value:.2f} mm (permis {limit:.2f})", icon='ERROR' if over else 'CHECKMARK')
            else:
                limit = props.tolerance_posterior   # no anterior zone: this limit is the whole arch's
                over = overlap > limit + params.OCC_LIMIT_MARGIN
                res.label(text=f"Chevauchement max {overlap:.2f} mm (permis {limit:.2f})",
                          icon='ERROR' if over else 'CHECKMARK')
            if overlap > params.OCC_OVERLAP_MAX:
                res.label(text=f"Au-delà de {params.OCC_OVERLAP_MAX:g} mm : meulage important", icon='BLANK1')
            elif overlap > params.OCC_OVERLAP_RARE:
                res.label(text=f"Plus de {params.OCC_OVERLAP_RARE:g} mm : au-delà du meulage habituel", icon='BLANK1')
            if overlap > 3.0:
                res.label(text="Vérifier : normales inversées ou bords du scan ?", icon='BLANK1')
            col = box.column(align=True)
            col.label(text="Surface de contact (mm²)")
            row = col.row(align=True)
            for name, area in (("D", props.area_right), ("Ant", props.area_anterior), ("G", props.area_left)):
                row.label(text=f"{name} {area:.0f}", icon='CHECKMARK' if area >= params.OCC_TRIPOD_MIN_AREA else 'X')
            stable = occlusion_seating.tripod(props)
            col.label(text="Tripode stable" if stable else "Pas de tripode : contacts manquants",
                      icon='CHECKMARK' if stable else 'ERROR')
            if not current:
                box.operator("omfs.refresh_overlap_map", text="Position changée : actualiser", icon='FILE_REFRESH')
        if props.show_map:
            leg = box.column(align=True)
            leg.scale_y = 0.8
            for icon, text in occlusion_seating.legend():
                leg.label(text=text, icon=icon)

    def draw_segmental(self, context, box, props):
        scene = context.scene
        row = box.row(align=True)
        row.label(text="Étape 2 : segmentaire (au besoin)", icon='MOD_EXPLODE')
        copy = occlusion_segments.setup_copy(scene, props.upper)
        if copy is not None:
            row.prop(scene.omfs_segmental, "show", text="", icon='HIDE_OFF' if scene.omfs_segmental.show else 'HIDE_ON')
        pieces = occlusion_segments.segments_of(scene, copy) if copy is not None else []
        block = occlusion.find_block(scene, 'UPPER')
        if not pieces:
            if block is None or occlusion.movement_summary(scene, block) is None:
                draw_text(box, context, "Assoyez d'abord l'arcade en un morceau (étape 1) : les segments partiront "
                                        "de cette position.")
            box.operator("omfs.segmental_cuts", icon='SCULPTMODE_HLT')
        box.prop(scene.omfs_segmental, "lower_faded", toggle=True, icon='XRAY')
        if copy is None:
            draw_text(box, context, "Sur une copie de l'arcade du haut : un trait médian palatin, et un trait proposé "
                                    "entre chaque dent (centré entre les racines). Cliquez ceux à faire.")
            return
        n = len(occlusion_segments.chosen(copy))
        if not pieces:
            st = occlusion_segments._state.get(copy.name)
            segments = st['count'] if st is not None and st.get('key') is not None else None
            row = box.row(align=True)
            row.label(text=f"{copy.name} : {n} trait(s)" + (f", {segments} segment(s)" if segments else ""),
                      icon='CHECKMARK')
            if n:
                row.operator("omfs.segmental_clear", text="", icon='TRASH')
                box.operator("omfs.split_segments", icon='MOD_EXPLODE')
            return
        draw_text(box, context, "Les segments partent de l'assise en un morceau : placez ceux qui restent à placer, les "
                                "postérieurs d'abord (Sélectionner, G / R au besoin, puis Asseoir). "
                                "Selon la courbe : ses points de contact suivent ceux de ses voisins.")
        for seg in pieces:
            sub = box.box()
            row = sub.row(align=True)
            row.label(text=seg.name + (" (antérieur)" if seg.omfs_setup.anterior else ""), icon='MESH_DATA')
            row.operator("omfs.select_segment", text="", icon='RESTRICT_SELECT_OFF').segment_name = seg.name
            row.operator("omfs.segment_back", text="", icon='LOOP_BACK').segment_name = seg.name
            sub.prop(seg.omfs_setup, "hold", slider=True)
            row = sub.row(align=True)
            op = row.operator("omfs.seat_segment", text="Asseoir", icon='SNAP_FACE')
            op.segment_name, op.curve = seg.name, False
            col = row.row(align=True)
            col.enabled = bool(seg.omfs_setup.contacts)
            op = col.operator("omfs.seat_segment", text="Selon la courbe", icon='CURVE_BEZCURVE')
            op.segment_name, op.curve = seg.name, True
            if seg.omfs_setup.last_turn >= 0:
                sub.label(text=f"Dernière assise : rotation {seg.omfs_setup.last_turn:.1f}°", icon='BLANK1')
        box.operator("omfs.unsplit_segments", icon='LOOP_BACK')
        from . import bony_segments
        bony = bony_segments.pieces(context.scene)
        row = box.row(align=True)
        row.scale_y = 1.2
        row.operator("omfs.carry_cuts_to_bone", icon='MOD_EXPLODE',
                     text="Reporter les traits sur l'os du Le Fort" if not bony else "Refaire le report sur l'os")
        if bony:
            row.operator("omfs.remove_bony_segments", text="", icon='X')

    def draw_preposition(self, context, box, props):
        box.label(text="Préposition de l'arcade du haut", icon='ORIENTATION_GIMBAL')
        draw_text(box, context, "Avant l'assise. Change la position de départ du scan, pas son bloc "
                                "(Retour préop la garde).")
        if occlusion.upper_frozen(props):
            draw_text(box, context, "Position initiale de l'arcade du haut cannée sur le CBCT (Teeth "
                                    "Registration) : elle ne change plus. Pas de préposition.")
            return
        col = box.column(align=True)
        col.operator("omfs.flip_upper_arch", icon='FILE_REFRESH')
        adjusting = not locking.is_locked(props.upper)
        col.operator("omfs.adjust_upper_arch", text="Terminer l'ajustement" if adjusting else "Ajuster à la main",
                     icon='CHECKMARK' if adjusting else 'UNLOCKED', depress=adjusting)
        if adjusting:
            draw_text(box, context, "G : déplacer, R : tourner (X / Y / Z pour un axe). Puis Terminer.")


class OMFS_PT_splint(bpy.types.Panel):
    bl_label = "Object creator: Splint / Chape"
    bl_idname = "OMFS_PT_splint"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"

    @staticmethod
    def arch(col, scene, slot, label, pieces, jaw=None):
        """One arch: any surface of the scene, a dental STL from the disk, or the plan's CBCT teeth."""
        props = scene.omfs_splint
        row = col.row(align=True)
        row.prop(props, slot, text=label)
        row.operator("omfs.arch_from_file", text="", icon='FILE_FOLDER').slot = slot
        row = col.row(align=True)
        for key, text in (('UPPER', "Dents du haut"), ('LOWER', "Dents du bas")):
            if jaw in (None, key):
                op = row.operator("omfs.arch_from_scene", text=f"{text} de la scène" if jaw else text, icon='OUTLINER_OB_MESH')
                op.slot, op.jaw = slot, key
        chosen = splint.is_arch(getattr(props, slot))
        if pieces and (len(pieces) > 1 or not chosen):
            what = f"{len(pieces)} segments" if len(pieces) > 1 else pieces[0].name
            col.label(text=f"{label}: {what}" + ("" if chosen else " (assise)"), icon='LINKED')
        col.separator()

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = scene.omfs_splint
        layout.row().prop(props, "kind", expand=True)
        col = layout.column(align=True)
        if props.kind == 'CHAPE':
            self.arch(col, scene, 'cap_arch', "Arcade", splint.cap_pieces(scene))
        else:
            self.arch(col, scene, 'upper', "Haut", splint.upper_pieces(scene), 'UPPER')
            self.arch(col, scene, 'lower', "Bas", splint.lower_pieces(scene), 'LOWER')
            hint = ("mandibule opérée, arcade du haut en préop." if props.kind == 'INTERMEDIATE'
                    else "les deux arcades en occlusion finale.")
            draw_text(layout, context, f"Arcades d'abord en place: {hint} Trous permis aux points de contact.")
        if any(splint.is_cbct(o) for o in splint.arches(scene)):
            draw_text(layout, context, "Dents du CBCT: couronnes moins précises qu'une empreinte.")
        if props.kind != 'CHAPE':
            plan = [{o.omfs.role == 'TEETH' for o in pieces}
                    for pieces in (splint.upper_pieces(scene), splint.lower_pieces(scene))]
            if all(plan) and plan[0] != plan[1]:
                draw_text(layout, context, "Une arcade vient du plan, l'autre d'une empreinte: vérifiez qu'elles sont "
                                           "en place l'une par rapport à l'autre.")

        box = layout.box()
        if props.kind == 'CHAPE':
            box.label(text="1. Courbe d'arcade", icon='CURVE_BEZCURVE')
            draw_text(box, context, "Cliquez 5 à 7 points sur les faces occlusales, d'une dernière molaire à "
                                    "l'autre en passant par les incisives. La courbe passe par chaque point.")
            curve = splint.find_curve(scene)
            n = len(splint.curve_points(curve))
            box.operator("omfs.arch_curve_click", text="Ajouter des points" if n else "Cliquer les points",
                         icon='RESTRICT_SELECT_OFF')
            if n:
                box.label(text=f"{n} points, {splint.curve_length(curve):.0f} mm", icon='CHECKMARK' if n >= 5 else 'INFO')
                row = box.row(align=True)
                row.operator("omfs.arch_curve_undo", text="Dernier", icon='BACK')
                row.operator("omfs.arch_curve_edit", text="Modifier", icon='EDITMODE_HLT')
                row.operator("omfs.arch_curve_clear", text="", icon='TRASH')
                if curve.mode == 'EDIT':
                    draw_text(box, context, "G: déplacer (aimanté aux surfaces), X: supprimer. Tab pour terminer.")
            ready = n >= 2
        else:
            box.label(text="1. Points de couverture", icon='EMPTY_SINGLE_ARROW')
            draw_text(box, context, "Sur la face vestibulaire des dents, cliquez jusqu'où la gouttière les "
                                    "recouvre: quelques points par côté et un en avant, en haut et en bas. "
                                    "Cliquez-glissez un point pour l'ajuster: deux surfaces lisses passent par eux.")
            box.operator("omfs.splint_points", icon='RESTRICT_SELECT_OFF')
            for side, label in (('U', "Haut"), ('L', "Bas")):
                placed = splint.coverage_points(scene, side)
                row = box.row(align=True)
                row.label(text=f"{label}: {len(placed)} point(s)", icon='CHECKMARK' if placed else 'ERROR')
                for obj in placed:
                    row.operator("omfs.remove_splint_point", text="", icon='X').name = obj.name
            if splint.coverage_points(scene):
                box.operator("omfs.remove_splint_point", text="Effacer tous les points", icon='TRASH').name = ""
            others = splint.other_points(scene)
            if others:
                row = box.row(align=True)
                row.label(text=f"{len(others)} sur d'autres arcades (ignorés)", icon='INFO')
                row.operator("omfs.remove_splint_point", text="", icon='TRASH').others = True
            ready = bool(splint.coverage_points(scene, 'U')) and bool(splint.coverage_points(scene, 'L'))

        box = layout.box()
        box.label(text="2. Bloc paramétrique", icon='MESH_CUBE')
        box.enabled = ready
        col = box.column(align=True)
        col.label(text="Débord au-delà des couronnes")
        if props.kind == 'CHAPE':
            col.prop(props, "buccal_margin")
            col.prop(props, "lingual_margin")
            col = box.column(align=True)
            col.label(text="Profondeur sur les dents (depuis la courbe)")
            col.prop(props, "depth_up", text="Au-dessous" if splint.cap_on_upper(scene) else "Au-dessus")
            col.prop(props, "cap_depth")
        else:
            col.prop(props, "splint_buccal_margin")
            col.prop(props, "splint_lingual_margin")
            box.prop(props, "outline_smooth")
        box.prop(props, "resolution")
        box.prop(props, "edge_round" if props.kind == 'CHAPE' else "splint_edge_round")
        blank = splint.find_blank(scene)
        if blank is None:
            box.operator("omfs.build_splint_blank", icon='MESH_CUBE')
        else:
            stale = splint.blank_stale(scene, blank)
            box.operator("omfs.build_splint_blank", text="Points, courbe ou arcades modifiés: mettre à jour" if stale
                         else "Reconstruire le bloc", icon='ERROR' if stale else 'FILE_REFRESH')
        info = splint.blank_info(blank) if blank else {}
        if info:
            box.label(text=f"{info['length']:.0f} mm de long, {info['width_min']:.1f} à "
                           f"{info['width_max']:.1f} mm de large")

        box = layout.box()
        box.label(text="3. Empreinte des dents (projection)", icon='MOD_SHRINKWRAP')
        box.enabled = blank is not None
        draw_text(box, context, "Le dessus et le dessous du bloc sont poussés le long de l'axe d'insertion "
                                "(le haut du référentiel) jusqu'aux dents: les contre-dépouilles sont comblées.")
        box.prop(props, "imprint", toggle=True, icon='MOD_SHRINKWRAP')
        box.prop(props, "clearance")
        if info.get("imprint"):
            box.label(text=f"Épaisseur min. {info['thinnest']:.2f} mm", icon='CHECKMARK')
            if info["contact_area"] > 0:
                box.label(text=f"Contacts (trous): {info['contact_area']:.1f} mm²", icon='INFO')

        box = layout.box()
        box.label(text="4. Objet solide", icon='MESH_DATA')
        box.enabled = blank is not None
        draw_text(box, context, "Fige la gouttière en un objet à part: les réglages ne la changent plus, "
                                "trous aux contacts. Le texte déjà placé suit. Le bloc reste, caché.")
        box.operator("omfs.solidify_splint", icon='MESH_DATA')
        for solid in splint.find_solids(scene):
            info = splint.blank_info(solid)
            row = box.row()
            row.label(text=solid.name, icon='CHECKMARK' if info.get("open_edges") == 0 else 'ERROR')
            row.label(text="fermé" if info.get("open_edges") == 0 else f"{info.get('open_edges')} arêtes ouvertes")
        if blank is not None and blank.hide_get():
            box.operator("omfs.show_splint_blank", icon='HIDE_OFF')

        part = splint.current_part(context)
        box = layout.box()
        box.label(text="Trous pour fil d'ostéosynthèse (optionnel)", icon='MOD_WIREFRAME')
        box.enabled = part is not None
        draw_text(box, context, "Dans le débord vestibulaire seulement, entre les dents : jamais sur les "
                                "empreintes. Clic, glisser, clic. Un seul Boolean soustrait tous les trous.")
        row = box.row(align=True)
        row.prop(props, "wire_hole_diameter")
        row.operator("omfs.add_wire_hole", icon='ADD')
        placed = splint_holes.holes(scene)
        if placed:
            col = box.column(align=True)
            for hole in placed:
                row = col.row(align=True)
                row.label(text=hole.name, icon='MESH_CYLINDER')
                row.operator("omfs.remove_wire_hole", text="", icon='X').name = hole.name

        if props.kind != 'CHAPE':
            solid = opening_relief.target(context)
            box = layout.box()
            box.label(text="Ouverture de la mâchoire", icon='DRIVER_ROTATIONAL_DIFFERENCE')
            draw_text(box, context, "La plaque fixée en haut, les dents du bas doivent sortir de leurs empreintes le long de "
                                    "l'arc des condyles. Creuse le dessous là où ça accroche, sur une copie.")
            col = box.column()
            col.enabled = solid is not None
            col.prop(props, "relief_margin")
            done = opening_relief.info(solid)
            col.operator("omfs.relieve_opening", text="Refaire l'allégement" if done else "Alléger pour l'ouverture",
                         icon='FILE_REFRESH' if done else 'MOD_SMOOTH')
            if solid is None:
                box.label(text="Solidifiez d'abord la plaque", icon='INFO')
            if done:
                lines, warn = opening_relief.summary(solid)
                for i, line in enumerate(lines):
                    box.label(text=line, icon='ERROR' if warn and i >= 3 else 'CHECKMARK' if i == 0 else 'BLANK1')
                box.prop(props, "show_relief")

        box = layout.box()
        box.label(text="5. Texte et vérification", icon='FONT_DATA')
        box.enabled = part is not None
        if part is None:
            return
        draw_text_tool(box, context, part)


def draw_text_tool(layout, context, part):
    """The universal text tool on one part: the selected text's own settings (live) or the next
    text's, the texts already on the part, then the print check and the STL export."""
    layout.label(text=f"Sur: {part.name}", icon='OBJECT_DATA')
    active = context.view_layer.objects.active
    if text_labels.is_label(active) and active.omfs_text.part == part:
        t = active.omfs_text                     # the selected text: its own settings, live
        col = layout.column(align=True)
        col.prop(t, "text")
        col.row(align=True).prop(t, "mode", expand=True)
        col.prop(t, "height")
        col.prop(t, "depth")
        row = layout.row()
        row.label(text=f"Lettres: {t.letter_height:.1f} mm",
                  icon='CHECKMARK' if t.letter_height >= params.TEXT_MIN_HEIGHT else 'ERROR')
        row.operator("omfs.remove_text", text="", icon='TRASH').label_name = active.name
        layout.operator("omfs.select_text", text=f"Nouveau texte sur {part.name}", icon='ADD').label_name = part.name
    else:
        draw_text(layout, context, "Cliquez où le texte commence, puis où il finit: les lettres remplissent "
                                   "l'espace entre les deux clics et se lisent de l'extérieur.")
        settings = context.scene.omfs_text_next
        col = layout.column(align=True)
        col.prop(settings, "text")
        col.row(align=True).prop(settings, "mode", expand=True)
        col.prop(settings, "height")
        col.prop(settings, "depth")
        op = layout.operator("omfs.place_text", icon='RESTRICT_SELECT_OFF')
        op.part_name, op.settings_path = part.name, "omfs_text_next"
    labels = text_labels.labels_on(part)
    if labels:
        col = layout.column(align=True)
        for label in labels:
            row = col.row(align=True)
            row.operator("omfs.select_text", text=label.name, icon='SMALL_CAPS',
                         depress=label == active).label_name = label.name
            row.operator("omfs.remove_text", text="", icon='TRASH').label_name = label.name

    col = layout.column(align=True)
    row = col.row(align=True)
    is_splint = splint.is_part(part)
    row.operator("omfs.check_splint" if is_splint else "omfs.check_part", icon='CHECKMARK').part_name = part.name
    row.operator("omfs.export_part", icon='EXPORT').part_name = part.name
    result = text_labels.last_check(part)
    if result:
        ok = result["open_edges"] == 0 and result["volume"] > 0
        before = result.get("open_before", result["open_edges"])
        if ok or not result["open_edges"]:
            col.label(text="Maillage fermé" if ok else "Maillage à l'envers (volume négatif)",
                      icon='CHECKMARK' if ok else 'ERROR')
        else:
            if before:
                col.label(text=f"{before} arêtes ouvertes d'origine", icon='ERROR')
            if result["open_edges"] > before:
                col.label(text=f"{result['open_edges'] - before} arêtes ouvertes par le texte", icon='ERROR')
            elif result["open_edges"] < before:
                col.label(text=f"{result['open_edges']} avec le texte", icon='INFO')
            elif result["texts"]:
                col.label(text="Aucune ouverture due au texte", icon='CHECKMARK')
        if result.get("thinnest") is not None:
            col.label(text=f"Épaisseur min. {result['thinnest']:.2f} mm", icon='INFO')
        for x in result["texts"]:
            if not x.get("written", True):
                col.label(text=f"{x['name']}: rien d'écrit sur la pièce", icon='ERROR')
            elif x["wall"] is not None:
                good = x["wall"] >= params.PRINT_MIN_WALL
                col.label(text=f"{x['name']}: {x['wall']:.2f} mm sous la gravure",
                          icon='CHECKMARK' if good else 'ERROR')
        col.label(text="Prêt à imprimer" if result["ok"] else "À corriger",
                  icon='CHECKMARK' if result["ok"] else 'ERROR')


class OMFS_PT_text(bpy.types.Panel):
    bl_label = "Texte (gravure / relief)"
    bl_idname = "OMFS_PT_text"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        draw_text(layout, context, "Écrire sur n'importe quelle pièce à imprimer: modèle, gouttière, chape, "
                                   "guide, reconstruction... Sélectionnez la pièce (ou choisissez-la ici).")
        part = text_labels.target(context)
        active = context.view_layer.objects.active
        if part is None:
            if active is not None and active.type == 'MESH' and active.omfs.role in text_labels.ANATOMY:
                draw_text(layout, context, f"{active.name}: anatomie du CBCT ou du scanner, jamais modifiée. "
                                           "Écrivez sur un modèle, un guide ou une chape.")
            layout.prop(context.scene, "omfs_text_target")
            return
        if part != active and not text_labels.is_label(active):
            layout.prop(context.scene, "omfs_text_target")
        draw_text_tool(layout, context, part)


class OMFS_PT_model(bpy.types.Panel):
    bl_label = "Création de modèle (base)"
    bl_idname = "OMFS_PT_model"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.omfs_model
        draw_text(layout, context, "Ferme un scan d'arcade ouvert en modèle imprimable: paroi droite et base "
                                   "plane. Aucun sommet du scan ne bouge; rien n'est retiré dans la zone des dents.")
        layout.prop(settings, "scan")
        col = layout.column(align=True)
        col.prop(settings, "height")
        col.prop(settings, "fringe")
        col.prop(settings, "outline_smooth")
        col = layout.column(align=True)
        col.prop(settings, "teeth_band")
        col.prop(settings, "teeth_radius")
        layout.prop(settings, "include_palate")
        col = layout.column(align=True)
        col.prop(settings, "use_bar")
        col.prop(settings, "bar_diameter")
        layout.prop(settings, "flip")
        model = model_base.model_of(context.scene, settings.scan) if model_base.is_scan(settings.scan) else None
        layout.operator("omfs.make_model", text="Recréer le modèle" if model else "Créer le modèle", icon='MESH_CUBE')
        error = model_base.last_error(model)
        if error:
            warn = layout.box()
            warn.alert = True
            warn.label(text="Modèle pas à jour", icon='ERROR')
            draw_text(warn, context, f"{error}. Le modèle affiché est celui des réglages précédents.")
        report = model_base.last_report(model)
        if report:
            col = layout.box().column(align=True)
            col.label(text=model.name, icon='MESH_DATA')
            if report["palate"]:
                col.label(text=f"Palais complet gardé: base à {report['height']:.1f} mm", icon='CHECKMARK')
            else:
                col.label(text=("Palais retiré, fer à cheval" if report.get("palate_removed") else "Fer à cheval")
                               + f": base à {report['height']:.1f} mm"
                               + (", barre de renfort" if report["bar"] else ", sans barre"),
                          icon='CHECKMARK' if report["bar"] else 'ERROR')
                if report["bar"]:
                    joined = report["bar_anchored"] and report["pieces"] == 1
                    col.label(text="Barre ancrée des deux côtés, modèle d'un seul morceau" if joined else
                              f"Barre mal reliée ({report['pieces']} morceaux): changer le diamètre ou la hauteur",
                              icon='CHECKMARK' if joined else 'ERROR')
            col.label(text=f"Scan gardé intact: {report['kept']} sommets (aucun déplacé)", icon='CHECKMARK')
            lost = report["protected_removed"]
            col.label(text=f"Zone des dents: {report['protected']} sommets, {lost} retiré(s)",
                      icon='CHECKMARK' if lost == 0 else 'ERROR')
            if report["protected_edge"]:
                col.label(text=f"Plus {report['protected_edge']} au ras du bord ouvert / débris détachés", icon='INFO')
            col.label(text=f"Retirés: {report['removed']} sommets (frange, débris, sous la base)", icon='INFO')
            if report["patched"]:
                col.label(text=f"Petits trous comblés: {report['patched']}", icon='INFO')
            if report["outline_crossings"]:
                col.label(text=f"Contour de base croisé {report['outline_crossings']} fois: lisser plus",
                          icon='ERROR')
            col.label(text="Fermé (étanche)" if report["open_edges"] == 0 else f"{report['open_edges']} arêtes ouvertes",
                      icon='CHECKMARK' if report["open_edges"] == 0 else 'ERROR')
        draw_bite_check(layout, context)
        draw_model_pins(layout, context)


def draw_model_pins(layout, context):
    box = layout.box()
    box.label(text="Pins de repositionnement (modèles)", icon='SNAP_ON')
    draw_text(box, context, "Les mêmes pins que le guide: femelles debout sur la base du modèle du bas "
                            "(clic, glisser, clic), une tige les relie au modèle; puis un bras depuis le "
                            "modèle du haut pour chaque pin. Imprimés, les deux modèles s'emboîtent dans "
                            "l'occlusion planifiée.")
    settings = context.scene.omfs_model
    lower, upper = model_base.pin_models(context.scene)
    col = box.column(align=True)
    for prop, found in (("pin_lower", lower), ("pin_upper", upper)):
        col.prop(settings, prop)
        if getattr(settings, prop) is None and found is not None:
            col.label(text=f"   par défaut: {found.name}", icon='LINKED')
    col = box.column(align=True)
    col.operator("omfs.add_model_pin", icon='ADD')
    col.operator("omfs.add_pin_arm", text="Bras depuis le modèle du haut (un clic par pin)",
                 icon='CURVE_BEZCURVE').kind = 'MODEL'
    p = context.scene.omfs_pins
    col = box.column(align=True)
    for name in ("base_diameter", "tip_diameter", "cone_length", "clearance", "shoulder_diameter", "back_length",
                 "wall", "floor", "stem_diameter", "arm_diameter"):
        col.prop(p, name)
    for site in pins.sites(context.scene, 'MODEL'):
        s = site.omfs_pin
        row = box.row()
        row.label(text=f"{site.name}: {'bras' if s.has_arm else 'femelle'}", icon='CHECKMARK' if s.has_arm else 'DOT')
        row.operator("omfs.remove_pin", text="", icon='TRASH').site_name = site.name


def draw_bite_check(layout, context):
    box = layout.box()
    box.label(text="Occlusion et STL Bite", icon='SNAP_FACE')
    settings = context.scene.omfs_model
    bite, upper, lower = model_base.bite_scans(context.scene)
    col = box.column(align=True)
    for prop, found in (("bite", bite), ("upper", upper), ("lower", lower)):
        row = col.row(align=True)
        row.prop(settings, prop)
        if getattr(settings, prop) is None and found is not None:
            col.label(text=f"   par défaut: {found.name}", icon='LINKED')
    box.operator("omfs.check_bite", icon='CHECKMARK')
    result = model_base.last_bite(context.scene)
    if result is None:
        return
    col = box.column(align=True)
    if model_base.bite_stale(context.scene, result):
        col.label(text="Un objet a bougé depuis: revérifier", icon='TIME')
        return
    if result["ok"]:
        col.label(text="L'occlusion correspond au STL Bite", icon='CHECKMARK')
    else:
        col.alert = True
        col.label(text="L'occlusion ne correspond pas au STL Bite", icon='CANCEL')
    col.label(text=f"Bite posé sur les deux arcades: {result['together'] * 100:.0f} % de ses points",
              icon='CHECKMARK' if result["together"] >= params.BITE_MIN_FIT else 'X')
    col.label(text=f"Parties: haut {result['upper_share'] * 100:.0f} %, bas {result['lower_share'] * 100:.0f} %",
              icon='CHECKMARK' if min(result["upper_share"], result["lower_share"]) >= params.BITE_MIN_SHARE else 'X')
    if result["gap"] is not None:
        good = result["gap"] <= params.BITE_TOLERANCE and result["angle"] <= params.BITE_MAX_ANGLE
        col.label(text=f"Écart haut / bas: {result['gap']:.2f} mm, {result['angle']:.1f}°",
                  icon='CHECKMARK' if good else 'X')


class OMFS_PT_guide(bpy.types.Panel):
    bl_label = "Mode création"
    bl_idname = "OMFS_PT_guide"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        props = context.scene.omfs_guide
        draw_text(layout, context, "Atelier d'outils natifs de Blender. Survolez un bouton pour son "
                                   "explication, son raccourci et l'équivalent Meshmixer.")
        box = layout.box()
        guide = guide_workshop.target_guide(context)
        box.label(text="Objet à modifier", icon='MOD_BUILD')
        box.prop(props, "guide", text="", icon='MESH_DATA')
        if props.guide is None:
            box.label(text=f"Par défaut: {guide.name}" if guide else "Sélectionnez un objet, ou choisissez-le ici")
        if guide_workshop.is_protected(context.active_object):
            col = box.column()
            draw_text(col, context, f"{context.active_object.name} vient du CBCT: il n'est jamais modifié. "
                                    "Les outils peuvent en modifier une copie.")
            col.operator("omfs.workshop_copy", icon='DUPLICATE')
        obj = context.active_object
        layout.label(text=f"Actif: {obj.name if obj else '-'}   Mode: {context.mode.replace('_', ' ').title()}")
        if context.mode != 'OBJECT':
            tool_button(layout, 'OBJECT_MODE')


def draw_pins_settings(layout, context):
    p = context.scene.omfs_pins
    layout.prop(p, "cap")
    col = layout.column(align=True)
    col.label(text="Pin conique (butée = épaulement sur le plan)")
    for name in ("base_diameter", "tip_diameter", "cone_length", "clearance", "tip_gap", "shoulder_diameter",
                 "back_length"):
        col.prop(p, name)
    col = layout.column(align=True)
    col.label(text="Bossage femelle et bras")
    for name in ("wall", "floor", "embed", "arm_diameter"):
        col.prop(p, name)
    col = layout.column(align=True)
    row = col.row(align=True)
    row.label(text="Renforts entre les bras")
    if p.braces:
        row.operator("omfs.pin_braces", text="", icon='X').remove = True
    for name in ("brace_at", "brace_diameter"):
        col.prop(p, name)
    col = layout.column(align=True)
    col.label(text="Renfort entre deux points")
    col.prop(p, "reinforce_diameter")
    for part in pins.reinforcements(context.scene):
        row = col.row(align=True)
        row.alert = bool(part.get("omfs_warning"))
        row.label(text=f"{part.name} → {part.get('omfs_target', '?')}", icon='ERROR' if row.alert else 'MESH_CYLINDER')
        row.operator("omfs.remove_reinforcement", text="", icon='X').part_name = part.name
        if part.get("omfs_warning"):
            draw_text(col, context, "Dépasse le rebord: cliquez plus loin du bord, ou réduisez le diamètre")
    col = layout.column(align=True)
    col.label(text="Appui osseux (largeur = Ø du bras)")
    for name in ("rest_thickness", "rest_gap"):
        col.prop(p, name)
    for site in pins.sites(context.scene, 'GUIDE'):
        s = site.omfs_pin
        row = layout.row()
        state = "bras" if s.has_arm else ("mâle" if s.has_male else "femelle")
        rest = s.has_rest and bpy.data.objects.get(pins.part_name(site, "appui osseux")) is not None
        row.label(text=f"{site.name}: {state}" + (" + appui osseux" if rest else ""),
                  icon='CHECKMARK' if s.has_arm else 'DOT')
        if rest:
            row.operator("omfs.remove_bone_rest", text="", icon='X').site_name = site.name
        row.operator("omfs.remove_pin", text="", icon='TRASH').site_name = site.name


def draw_screws(layout, context):
    """Bicortical screws: place them with two clicks, their exact lengths, move an end on the bone."""
    box = layout.box()
    box.label(text="Positionnement de vis bicorticale", icon='MOD_SCREW')
    draw_text(box, context, "Clic sur l'entrée (segment génien), clic sur la sortie (lingual du segment "
                            "proximal). Pour corriger, déplacez un bout: il glisse sur l'os, clic pour fixer.")
    box.prop(context.scene.omfs_screws, "diameter")
    box.operator("omfs.place_screws", icon='ADD')
    for screw in screws.screws(context.scene):
        s = screw.omfs_screw
        row = box.row(align=True)
        row.label(text=f"{screw.name}: {screws.length(screw):.2f} mm", icon='DOT')
        for end, label in (('ENTRY', "Entrée"), ('EXIT', "Sortie")):
            op = row.operator("omfs.move_screw_end", text=label)
            op.screw_name, op.end = screw.name, end
        row.operator("omfs.remove_screw", text="", icon='TRASH').screw_name = screw.name
        if s.entry_on and s.exit_on:
            box.label(text=f"   {s.entry_on} → {s.exit_on}"
                           + ("" if s.entry_on != s.exit_on else "  (même objet)"), icon='BLANK1')


def make_guide_section(section_id, title, text):
    """One collapsible sub-panel per workshop section."""
    def draw(self, context):
        layout = self.layout
        draw_text(layout, context, text)
        if section_id == 'BOOLEAN':
            draw_screws(layout, context)
            layout.prop(context.scene.omfs_guide, "cutter")
            active = context.active_object
            if cylinders.is_cylinder(active):
                col = layout.column(align=True)
                col.label(text=f"{active.name}: flèches bleues = longueur, orange = diamètre", icon='MESH_CYLINDER')
                col.prop(active.omfs_cylinder, "diameter")
                col.prop(active.omfs_cylinder, "length")
        if section_id == 'ZONES':
            layout.prop(context.scene.omfs_guide, "source")
            source = guide_workshop.paint_source(context)
            if context.scene.omfs_guide.source is None and source is not None:
                layout.label(text=f"   par défaut: {source.name}", icon='LINKED')
        if section_id in {'ZONES', 'MASK'} and guide_workshop.current_copy(context) is not None:
            layout.label(text=guide_workshop.zone_summary(context), icon='FACE_MAPS')
        if section_id == 'PINS':
            draw_pins_settings(layout, context)
        if section_id == 'SCULPT':
            layout.prop(context.scene.omfs_guide, "sharp_angle")
        col = layout.column(align=True)
        for t in guide_workshop.tools_in(section_id):
            if t.id == 'PIN_REST':
                continue                      # drawn beside the arms
            if t.id == 'PIN_ARMS':
                row = col.row(align=True)
                tool_button(row, 'PIN_ARMS')
                tool_button(row, 'PIN_REST')
            else:
                tool_button(col, t.id)
        if section_id == 'SHAPE':
            draw_modifiers(layout, context.active_object)

    return type(f"OMFS_PT_guide_{section_id.lower()}", (bpy.types.Panel,), {
        "bl_label": title, "bl_idname": f"OMFS_PT_guide_{section_id.lower()}", "bl_parent_id": "OMFS_PT_guide",
        "bl_space_type": 'VIEW_3D', "bl_region_type": 'UI', "bl_category": "OMFS",
        "bl_options": {'DEFAULT_CLOSED'}, "draw": draw,
    })


MODIFIER_FIELDS = {   # the one or two settings worth showing for each modifier type
    'DISPLACE': ("strength",), 'SOLIDIFY': ("thickness", "offset"), 'SMOOTH': ("factor", "iterations"),
    'REMESH': ("voxel_size",), 'BOOLEAN': ("object", "operation"),
}


def draw_modifiers(layout, obj):
    """The active object's modifier stack (the Properties editor is hidden in the OMFS layout)."""
    if obj is None or obj.type != 'MESH' or not obj.modifiers:
        return
    box = layout.box()
    box.label(text=f"Modificateurs de {obj.name} (dans l'ordre)", icon='MODIFIER')
    for mod in obj.modifiers:
        col = box.column(align=True)
        row = col.row(align=True)
        row.prop(mod, "show_viewport", text="")
        row.label(text=mod.name)
        op = row.operator("object.modifier_remove", text="", icon='X')
        op.modifier = mod.name
        for field in MODIFIER_FIELDS.get(mod.type, ()):
            col.prop(mod, field)


class OMFS_PT_tooth_bone(bpy.types.Panel):
    bl_label = "Modèle: dents + os en un seul volume"
    bl_idname = "OMFS_PT_tooth_bone"
    bl_parent_id = "OMFS_PT_guide"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.omfs_tooth_bone
        draw_text(layout, context, "Pour imprimer: comble l'espace mince autour des racines, unit les dents à l'os et "
                                   "vérifie le résultat. Les originaux sont cachés, jamais modifiés.")
        for name, used in zip(("bone", "teeth"), tooth_bone.sources(context.scene)):
            layout.prop(settings, name)
            if getattr(settings, name) is None:
                layout.label(text=f"   par défaut: {used.name}" if used else "   à choisir", icon='LINKED')
        layout.prop(settings, "gap")
        layout.operator("omfs.merge_tooth_bone", icon='SELECT_EXTEND')
        model = tooth_bone.last_model(context.scene)
        if model is not None:
            pieces, holes = model[tooth_bone.REPORT]
            good = pieces == 1 and holes == 0
            draw_text(layout, context, f"{model.name}: un seul volume fermé à la fusion" if good else
                      f"{model.name}: {pieces} morceaux, {holes} arêtes à corriger. Augmentez l'espace comblé.")


class OMFS_PT_guide_recipe(bpy.types.Panel):
    bl_label = "Recette pas à pas"
    bl_idname = "OMFS_PT_guide_recipe"
    bl_parent_id = "OMFS_PT_guide"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "OMFS"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        draw_text(layout, context, "[n] = numéro de la section où se trouve l'outil.")
        for title, steps in guide_workshop.RECIPE:
            box = layout.box()
            box.label(text=title, icon='TEXT')
            for i, step in enumerate(steps, start=1):
                draw_text(box, context, f"{i}. {step}")


GUIDE_SECTION_PANELS = tuple(make_guide_section(*s) for s in guide_workshop.SECTIONS)

classes = (OMFS_PT_case, OMFS_PT_view, OMFS_PT_section, OMFS_PT_registration, OMFS_PT_landmarks, OMFS_PT_reference_frame, OMFS_PT_osteotomy,
           OMFS_PT_movement, OMFS_PT_occlusion, OMFS_PT_splint, OMFS_PT_model, OMFS_PT_text,
           OMFS_PT_guide, *GUIDE_SECTION_PANELS, OMFS_PT_tooth_bone, OMFS_PT_guide_recipe)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
