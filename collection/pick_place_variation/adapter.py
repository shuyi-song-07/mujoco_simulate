from tasks.pick_place_variation.scene import create_model

controller_id='single_panda_pick_v1'
page='single_pick.html'
backend_module='simulation.mujoco.common.teleop_service'
config_patch_scope='all'
schema={'state':'single_panda_q7_yaw_width_m_s9','action':'single_base_xyz_rpy_width_m_a7','observation':'oblique_rgb','state_dim':9,'action_dim':7}

def create_controller(config,**kwargs):
    from tasks.pick_place_variation.controller import PickController
    return PickController(config,**kwargs)
