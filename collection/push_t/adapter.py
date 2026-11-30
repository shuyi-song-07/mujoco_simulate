"""Push-T scene, single-arm action schema, and collection entry point."""
controller_id = 'single_panda_push_v1'
page = 'single_arm.html'
backend_module = 'simulation.mujoco.common.teleop_service'
config_patch_scope = 'all'
schema = {"state": "single_panda_q7_yaw_width_m_s9", "action": "single_xyz_rpy_width_m_a7",
          "observation": "oblique_rgb", "state_dim": 9, "action_dim": 7}

def create_controller(config, **kwargs):
    from tasks.push_t.controller import PushController
    return PushController(config=config, **kwargs)

def create_model(config):
    from tasks.push_t.scene import create_model as factory
    return factory(config)
