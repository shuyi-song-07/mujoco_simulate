"""Historical controller-ID lookup. The Push-T task owns its collection wiring."""
from collection.push_t.adapter import (
    controller_id, page, backend_module, config_patch_scope, schema, create_controller, create_model,
)

TASK_IDS = ('push_t',)
