"""Task-local collection wiring; no duplicated controller implementation."""
from collection.common.adapters.dual_panda_v1 import (
    controller_id, page, backend_module, config_patch_scope, schema, create_controller, create_model,
)

independent_xy_hold = False
