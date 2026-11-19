"""Physical plate contact and stability, with separate released-success evidence."""
import numpy as np

CRITERION='legacy_physical_plate_support_stable'

class PlateMonitor:
    def __init__(self,config,*args,**kwargs):
        self.params=config['scene']['pick_place']
        self.since=self.released_since=None

    def update(self,c):
        p=self.params; model,data=c.model,c.data
        cube=model.geom('object_geom').id; plate=model.geom('target_plate_geom').id
        touch=any({int(k.geom1),int(k.geom2)}=={cube,plate} for k in data.contact)
        height=float(data.geom_xpos[plate,2]+model.geom_size[plate,1]+model.geom_size[cube,2])
        dz=abs(float(data.geom_xpos[cube,2])-height)
        v=data.qvel[c.object_dof_adr:c.object_dof_adr+6]
        stable=bool(touch and dz<=p['height_tolerance_m'] and np.linalg.norm(v[:3])<=p['linear_speed_m_s'] and np.linalg.norm(v[3:])<=p['angular_speed_rad_s'])
        fingers=set.union(*c.finger_geoms['left'])
        contact=any(cube in (k.geom1,k.geom2) and fingers.intersection((k.geom1,k.geom2)) for k in data.contact)
        released=bool(data.ctrl[c.left.gripper_actuator_id]>=200 and c.state_vector()[-1]>=.06 and not contact)
        now=float(data.time)
        self.since=(now if self.since is None else self.since) if stable else None
        self.released_since=(now if self.released_since is None else self.released_since) if stable and released else None
        good=lambda t:t is not None and now-t>=p['stable_seconds']-1e-9
        success=good(self.since) and str(c.task_state)!='FAIL'
        return dict(success=success,task_success=success,physical_success=success,terminal=success or str(c.task_state)=='FAIL',
            released_success=good(self.released_since),gripper_released=released,touching_plate=touch,on_plate=stable,
            criterion=CRITERION,task_success_criterion=CRITERION,reason=c.failure_reason,
            target_error={'xy_m':float(np.linalg.norm(data.geom_xpos[cube,:2]-data.geom_xpos[plate,:2])),'z_m':dz})

def collection_success(contact_control,controller,*args):
    return controller.success_monitor.update(controller)

rollout_monitor=PlateMonitor
