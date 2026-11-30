from pathlib import Path

import numpy as np

from ..interpolation import LocalShapeInterpolator


class RegionEditor:
    def __init__(self, selection, selection_path, up_axis=2):
        import polyscope as ps
        import polyscope.imgui as ui

        self.ps, self.ui = ps, ui
        self.selection = selection
        self.selection_path = Path(selection_path)
        self.mode = 0
        self.time = 0.5
        self.weight = 1.0
        self.selected = None
        self.interpolator = None
        self.message = (
            "Choose a mode, then click a vertex on Source. Save the selection when ready."
        )
        self.up_axis = up_axis
        pair = selection.pair
        scale = float(np.linalg.norm(np.ptp(pair.source, axis=0)))
        self.radius = 0.1 * scale
        self.radius_limits = (0.002 * scale, 0.5 * scale)
        self.offset = np.array([1.2 * scale, 0, 0])
        ps.set_use_prefs_file(False)
        ps.set_allow_headless_backends(True)
        ps.init()
        ps.set_up_dir("z_up" if up_axis == 2 else "y_up")
        ps.set_ground_plane_mode("none")
        self.source = ps.register_surface_mesh("Source", pair.source, pair.faces)
        self.source.set_selection_mode("vertices_only")
        self.source.set_smooth_shade(True)
        self.preview = ps.register_surface_mesh(
            "Preview", pair.source + self.offset, pair.faces, color=(0.62, 0.7, 0.85)
        )
        self.preview.set_smooth_shade(True)
        center = (pair.source.min(0) + pair.source.max(0)) / 2 + self.offset / 2
        ps.look_at(center + scale * np.array([0, -2.5, 1]), center)
        self._redraw()
        ps.set_open_imgui_window_for_user_callback(False)
        ps.set_user_callback(self.callback)

    def _redraw(self):
        ps = self.ps
        self.source.add_scalar_quantity(
            "ROI weights", self.selection.weights, vminmax=(0, 1), cmap="viridis", enabled=True
        )
        indices = self.selection.handle_vertices
        if len(indices):
            ps.register_point_cloud(
                "Handles", self.selection.pair.source[indices], radius=0.012, color=(1, 0.2, 0.1)
            )
            ps.register_point_cloud(
                "Handle targets",
                self.selection.handle_targets + self.offset,
                radius=0.012,
                color=(1, 0.6, 0),
            )
        else:
            ps.remove_point_cloud("Handles", error_if_absent=False)
            ps.remove_point_cloud("Handle targets", error_if_absent=False)

    def _changed(self):
        self.interpolator = None
        self.preview.update_vertex_positions(self.selection.pair.source + self.offset)
        self.message = "Selection changed; build the preview to apply it."
        self._redraw()

    def _perform(self, action):
        try:
            action()
        except (ValueError, OSError) as error:
            self.message = str(error)
            return False
        return True

    def _save(self):
        self.selection.save(self.selection_path)
        self.message = f"Saved: {self.selection_path}. Use --region-file to run interpolation."
        print(f"Saved region: {self.selection_path.resolve()}")

    def _build_preview(self):
        pair = self.selection.pair
        self.interpolator = LocalShapeInterpolator(
            pair.source,
            pair.target,
            pair.faces,
            self.selection.weights,
            self.selection.handle_vertices,
            self.selection.handle_targets,
        )
        self.preview.update_vertex_positions(self.interpolator(self.time) + self.offset)
        self.message = "Preview ready. Move Time to inspect the sequence."

    def _pick(self):
        pick = self.ps.get_selection()
        if not pick.is_hit:
            return
        if pick.structure_name == "Source":
            vertex = int(pick.local_index)
        elif pick.structure_name == "Handles":
            vertex = int(self.selection.handle_vertices[pick.local_index])
        else:
            return
        self.ps.reset_selection()
        self.selected = vertex
        if self.mode in (0, 1):
            self.selection.paint(vertex, self.radius, self.weight, erase=self.mode == 1)
        elif self.mode == 2:
            if vertex not in self.selection.handles:
                self.selection.set_handle(vertex)
        else:
            self.selection.remove_handle(vertex)
        self._changed()

    def callback(self):
        ui = self.ui
        width, _ = self.ps.get_window_size()
        ui.SetNextWindowPos((max(width - 350, 10), 10), ui.ImGuiCond_FirstUseEver)
        ui.SetNextWindowSize((340, 500), ui.ImGuiCond_FirstUseEver)
        visible = ui.Begin("Region editor")
        if visible:
            self._controls()
        ui.End()

    def _controls(self):
        ui = self.ui
        ui.PushItemWidth(180)
        ui.TextWrapped("Paint Source on the left; inspect Preview on the right.")
        ui.TextWrapped("Save the selection, then run interpolation with --region-file.")
        _, self.mode = ui.Combo(
            "Mode", self.mode, ["Paint ROI", "Erase ROI", "Add/select handle", "Remove handle"]
        )
        _, self.radius = ui.SliderFloat("Brush radius", self.radius, *self.radius_limits)
        _, self.weight = ui.SliderFloat("Paint weight", self.weight, 0, 1)
        if ui.Button("Undo"):
            self.selection.undo()
            self._changed()
        ui.SameLine()
        if ui.Button("Smooth active region"):
            self.selection.smooth()
            self._changed()
        ui.SameLine()
        if ui.Button("Clear"):
            self.selection.clear()
            self._changed()
        self._perform(self._pick)
        if self.selected in self.selection.handles:
            ui.TextUnformatted(f"Handle vertex: {self.selected}")
            changed, target = ui.InputFloat3("Handle target", self.selection.handles[self.selected])
            if changed and self._perform(lambda: self.selection.set_handle(self.selected, target)):
                self._changed()
            if ui.Button("Use target pose position"):
                self.selection.set_handle(self.selected)
                self._changed()
        ui.TextUnformatted(
            f"Active: {np.count_nonzero(self.selection.weights)} / {len(self.selection.weights)}; handles: {len(self.selection.handles)}"
        )
        if ui.Button("Build preview"):
            self._perform(self._build_preview)
        changed, self.time = ui.SliderFloat("Time", self.time, 0, 1)
        if changed and self.interpolator is not None:
            self.preview.update_vertex_positions(self.interpolator(self.time) + self.offset)
        if ui.Button("Save selection"):
            self._perform(self._save)
        ui.SameLine()
        if ui.Button("Save and close"):
            if self._perform(self._save):
                self.ps.unshow()
        ui.TextWrapped(self.message)
        ui.PopItemWidth()

    def show(self, screenshot=None):
        if screenshot is None:
            if self.ps.is_headless():
                raise ValueError(
                    "Interactive editing requires a display (WSLg/X11); use --screenshot for headless rendering"
                )
            self.ps.show()
        else:
            path = Path(screenshot)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.ps.frame_tick()
            self.ps.frame_tick()
            self.ps.screenshot(str(path), transparent_bg=False, include_UI=True)
