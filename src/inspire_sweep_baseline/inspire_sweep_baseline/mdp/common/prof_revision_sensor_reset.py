"""Reset the same ContactSensor buffer rows in one launch, without sampling edits."""
import torch
import warp as wp


@wp.struct
class _ResetField:
    scalar: wp.array(dtype=float)
    boolean: wp.array(dtype=wp.bool)
    width: int
    is_boolean: int
    value: float


@wp.kernel(enable_backward=False)
def _reset_fields(ids: wp.array(dtype=wp.int64), fields: wp.array(dtype=_ResetField)):
    selected, column = wp.tid()
    row = int(ids[selected])
    field = fields[column]
    if field.is_boolean:
        for i in range(field.width):
            field.boolean[row*field.width+i] = True
    else:
        for i in range(field.width):
            field.scalar[row*field.width+i] = field.value


class ResetRows:
    """Retain tensor owners and rebuild descriptors if a sensor reallocates data."""

    def __init__(self, fields, num_envs, device):
        wp.init()
        self.device, self.num_envs = str(device), num_envs
        self.all_ids = torch.arange(num_envs, device=device)
        self.fields = fields
        dummy_float = torch.empty(0, device=device)
        dummy_bool = torch.empty(0, dtype=torch.bool, device=device)
        self.owners = [dummy_float, dummy_bool, *(x[0] for x in fields)]
        descriptors = []
        for tensor, value in fields:
            if not tensor.is_contiguous() or tensor.shape[0] != num_envs or tensor.dtype not in (torch.float32, torch.bool):
                raise ValueError('Unsupported sensor reset buffer layout')
            if tensor.dtype == torch.bool and value != 1.:
                raise ValueError('Only the sensor outdated=True boolean reset is supported')
            f = _ResetField()
            f.width = tensor.numel()//num_envs
            f.is_boolean = int(tensor.dtype == torch.bool)
            f.value = value
            f.scalar = wp.from_torch(dummy_float if f.is_boolean else tensor.view(-1))
            f.boolean = wp.from_torch(tensor.view(-1) if f.is_boolean else dummy_bool)
            descriptors.append(f)
        self.descriptors = wp.array(descriptors, dtype=_ResetField, device=self.device)
        wp.load_module(module=_reset_fields.module, device=self.device)

    def reset(self, ids=None):
        # Let Torch preserve normal indexing semantics (including masks,
        # negative IDs and slices) and its bounds checks before the kernel.
        ids = self.all_ids if ids is None else self.all_ids[ids].reshape(-1)
        if len(ids):
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if ids.is_cuda else None
            wp.launch(_reset_fields, dim=(len(ids), len(self.fields)), inputs=[
                wp.from_torch(ids.contiguous()), self.descriptors], device=self.device, stream=stream)


class ContactResetBatch:
    """Defer standard contact resets only during this scene's reset transaction."""

    def __init__(self, env):
        from isaaclab.sensors import ContactSensor
        self.scene = env.scene
        self.num_envs, self.device = env.num_envs, env.device
        self.sensors = [s for s in self.scene.sensors.values() if type(s) is ContactSensor]
        self.originals = [s.reset for s in self.sensors]
        self.original_scene_reset = self.scene.reset
        self.deferred = False
        self.rows, self.signature = None, None
        self._refresh()
        for sensor, original in zip(self.sensors, self.originals):
            def forward(env_ids=None, original=original):
                if not self.deferred:
                    original(env_ids)
            sensor.reset = forward
        self.scene.reset = self.reset_scene

    def fields(self):
        fields, seen = [], set()
        for sensor in self.sensors:
            buffers = [(sensor._timestamp, 0.), (sensor._timestamp_last_update, 0.), (sensor._is_outdated, 1.),
                (sensor._data.net_forces_w, 0.), (sensor._data.net_forces_w_history, 0.)]
            if sensor.cfg.filter_prim_paths_expr:
                buffers += [(sensor._data.force_matrix_w, 0.), (sensor._data.force_matrix_w_history, 0.)]
            if sensor.cfg.track_air_time:
                buffers += [(getattr(sensor._data, k), 0.) for k in (
                    'current_air_time', 'last_air_time', 'current_contact_time', 'last_contact_time')]
            if sensor.cfg.track_contact_points:
                buffers.append((sensor._data.contact_pos_w, float('nan')))
            if sensor.cfg.track_friction_forces:
                buffers.append((sensor._data.friction_forces_w, 0.))
            for tensor, value in buffers:
                key = (tensor.data_ptr(), tensor.numel(), tensor.dtype, str(value))
                if key not in seen:
                    fields.append((tensor, value)); seen.add(key)
        return fields

    def _refresh(self):
        fields = self.fields()
        signature = tuple((t.data_ptr(), t.numel(), t.dtype, str(v)) for t, v in fields)
        if signature != self.signature:
            try:
                self.rows = ResetRows(fields, self.num_envs, self.device) if fields else None
            except ValueError:
                self.rows = None
            self.signature = signature

    def fill(self, env_ids=None):
        self._refresh()
        if self.rows is None:
            for original in self.originals:
                original(env_ids)
        else:
            self.rows.reset(env_ids)

    def reset_scene(self, env_ids=None):
        self.deferred = True
        try:
            self.original_scene_reset(env_ids)
        finally:
            self.deferred = False
        self.fill(env_ids)
