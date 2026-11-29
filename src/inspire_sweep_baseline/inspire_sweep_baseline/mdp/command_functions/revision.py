"""Episode-fixed Revision goal command, directly based on the Isaac Lab term."""

from isaaclab.managers import CommandTerm
import torch


class RevisionGoalCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._objects = env.scene[cfg.asset_name]
        rows = torch.arange(env.num_envs, device=env.device)
        ids = env.target_id[:, 0].long()
        self.target_init_state_w = self._objects.data.object_link_state_w[rows, ids].clone()
        self.pos_command_w = self.target_init_state_w[:, :3] + env.sweep_dir

    @property
    def command(self):
        return torch.cat((self.pos_command_w, self.target_init_state_w[:, 3:7]), dim=-1)

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        ids = self._env.target_id[env_ids, 0].long()
        self.target_init_state_w[env_ids] = self._objects.data.object_link_state_w[env_ids, ids]
        self.pos_command_w[env_ids] = self.target_init_state_w[env_ids, :3] + self._env.sweep_dir[env_ids]

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis):
        if debug_vis and not hasattr(self, "_goal_marker"):
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            self._goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/InspireRevision/target_goal",
                markers={"goal": sim_utils.SphereCfg(
                    radius=self.cfg.goal_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 1.0, 0.2)),
                )},
            ))
        if hasattr(self, "_goal_marker"):
            self._goal_marker.set_visibility(debug_vis)
        # Opt in only on the requested environment, and allocate no box geometry
        # in headless training. These bars are visual markers with no physics.
        show_box = (debug_vis and getattr(self._env.cfg, "target_box_debug_vis", False)
                    and (self._env.sim.has_gui() or self._env.sim.render_mode.value
                         >= self._env.sim.RenderMode.PARTIAL_RENDERING.value))
        if show_box and not hasattr(self, "_target_box_marker"):
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            self._target_box_marker = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/InspireRevision/target_box",
                markers={"edge": sim_utils.CuboidCfg(
                    size=(1., 1., 1.),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1., .22, .015), emissive_color=(.5, .06, .0)),
                )},
            ))
        if hasattr(self, "_target_box_marker"):
            self._target_box_marker.set_visibility(show_box)

    def _update_target_box(self, env_ids=None):
        """Track the physical target's full oriented bounds, never its observation proxy."""
        if (not hasattr(self, "_target_box_marker") or not self._target_box_marker.is_visible()
                or not hasattr(self, "_objects") or not hasattr(self._env, "_revision_bounds_t")):
            return
        from isaaclab.utils.math import quat_apply

        rows = (torch.arange(self.num_envs, device=self.device) if env_ids is None
                else torch.as_tensor(env_ids, device=self.device, dtype=torch.long))
        sources = self._env.target_id[rows, 0].long()
        bounds = self._env._revision_bounds_t[rows, sources]
        center = bounds.mean(-2)
        size = bounds[:, 1] - bounds[:, 0] + .006  # 3mm visual padding per face
        state = self._objects.data.object_link_state_w[rows, sources]
        # Four edges per local axis; the two other coordinates are +/- half-size.
        signs = size.new_tensor([(0, a, b) for a in (-1, 1) for b in (-1, 1)]
                                + [(a, 0, b) for a in (-1, 1) for b in (-1, 1)]
                                + [(a, b, 0) for a in (-1, 1) for b in (-1, 1)])
        local = center[:, None] + .5 * size[:, None] * signs
        rotation = state[:, None, 3:7].expand(-1, 12, -1)
        position = state[:, None, :3] + quat_apply(rotation, local)
        scale = torch.full_like(local, .002)
        for axis in range(3):
            scale[:, 4*axis:4*axis+4, axis] = size[:, axis, None]
        self._target_box_marker.visualize(
            translations=position.reshape(-1, 3), orientations=rotation.reshape(-1, 4),
            scales=scale.reshape(-1, 3))

    def _debug_vis_callback(self, event):
        if hasattr(self, "pos_command_w"):
            self._goal_marker.visualize(translations=self.pos_command_w)
            self._update_target_box()
