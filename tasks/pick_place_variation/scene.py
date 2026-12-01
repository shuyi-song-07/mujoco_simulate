"""Single Panda scene with seeded layouts and a gripper-aligned red cube."""
from pathlib import Path
from types import SimpleNamespace
import mujoco
import numpy as np
from .layout import DISTRACTOR_NAMES, LayoutSampler

ROOT = Path(__file__).resolve().parents[2]

def configure_xml(root, config):
    # The registered XML already contains the named operator cameras and EE site.
    return root

def create_model(config):
    binding = config['task_binding']
    directory = ROOT / binding['mesh_directory']
    assets = {p.name:p.read_bytes() for p in directory.iterdir() if p.suffix in {'.stl','.obj'}}
    model = mujoco.MjModel.from_xml_string((ROOT/binding['model_xml']).read_text('utf8'), assets)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    view = mujoco.MjvScene(model, maxgeom=2000)
    for name, spec in config['scene']['cameras'].items():
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = spec['lookat']
        camera.distance, camera.azimuth, camera.elevation = spec['distance'],spec['azimuth'],spec['elevation']
        mujoco.mjv_updateScene(model,data,mujoco.MjvOption(),None,camera,mujoco.mjtCatBit.mjCAT_ALL,view)
        a,b = view.camera
        cid = model.camera(name).id
        model.cam_pos[cid] = (a.pos+b.pos)*.5
        rotation=np.column_stack((np.cross(a.forward,a.up),a.up,-a.forward))
        mujoco.mju_mat2Quat(model.cam_quat[cid],rotation.flatten())
        model.cam_fovy[cid]=model.vis.global_.fovy
    return model

class Layout(LayoutSampler):
    def __init__(self,model,data,config):
        self.model,self.data=model,data
        self.cube_id=model.body('cooperative_object').id
        self.cube_qpos_address=int(model.jnt_qposadr[model.body_jntadr[self.cube_id]])
        self.cube_geom_id=model.geom('object_geom').id
        self.target_plate_id=model.body('target').id
        self.hand_id=model.body('left_hand').id
        home=mujoco.MjData(model)
        home.qpos[:7]=config['scene']['home_qpos']
        mujoco.mj_forward(model,home)
        rotation=home.xmat[self.hand_id].reshape(3,3)
        # Align the tabletop cube with the home hand's horizontal axes.
        self.initial_cube_yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))
        self.distractor_ids=[model.body(n).id for n in DISTRACTOR_NAMES]
        self.initial_target_z=float(config['scene']['target_position'][2])
        self.args=SimpleNamespace(**config['scene']['randomization'],task_mode='pick_place',table_top_z=.4,
            target_top_z=.416,cube_half_size=.03,cube_yaw_min_deg=0.,cube_yaw_max_deg=0.,
            observation_azimuth=config['training_camera']['azimuth'],observation_lookat_x=.48,observation_lookat_y=0.)

    def _body_id(self,name):
        if name=='cube':return self.cube_id
        return self.model.body(name if name in DISTRACTOR_NAMES else 'left_'+name).id

    def _geom_id(self,name):
        return self.model.geom('table_geom' if name=='table_surface' else name).id

    def _joint_id(self,name):
        return self.model.joint('left_'+name).id

    def sample(self,seed):
        self.rng=np.random.default_rng(seed)
        self.randomize_object_positions()
        red=next(item for item in self.current_layout if item['name']=='cube')
        yaw=red['yaw_rad']
        return dict(seed=int(seed),layout=self.current_layout,object_position=[*red['xy_m'],red['z_m']],
            object_yaw_rad=yaw,object_quaternion_wxyz=[np.cos(yaw/2),0.,0.,np.sin(yaw/2)],
            target_position=self.model.body_pos[self.target_plate_id].tolist(),target_yaw_rad=0.)

def initial_state(config,seed):
    model=create_model(config)
    return Layout(model,mujoco.MjData(model),config).sample(seed)

def reset(controller,object_position,yaw):
    return []

def preflight(config,seeds,demonstration_seeds=(),engineering_seeds=()):
    from .controller import PickController
    c=PickController(config)
    cases=[]
    for seed in seeds:
        c.reset(seed); c.step(.4)
        cases.append(dict(seed=seed,initial_state=c.initial_state,finite=bool(np.isfinite(c.data.qpos).all())))
    return {'cases':cases,'summary':{'count':len(cases),'all_finite':all(x['finite'] for x in cases)}}

def dataset_adapter():
    from dataset.pick_place_variation.adapter import adapter_factory
    return adapter_factory()
