import numpy as np
from tasks.pick_place_variation.success import CRITERION

class PickExecutor:
    version='single-panda-plate-executor-v1'
    def __init__(self,controller,config=None):
        self.controller=controller
        self.config={'control_hz':60}
        if config and config!=self.config:raise ValueError('Unsupported placement executor settings')

    def apply(self,action,dt=1/60):
        if not np.isclose(dt,1/60):raise ValueError('Expected 60 Hz control')
        return self.controller.apply_action(action)

create_executor=PickExecutor

def validate_success(settings):
    if settings['task_success_criterion']!=CRITERION or settings['version']!='single-panda-plate-placement-v1':
        raise ValueError('Unexpected plate placement success criterion')

def validate_scene(settings,config):
    if config['scene']['pick_place']['metric']!=CRITERION:raise ValueError('Wrong physical scene')

def success_description(default):
    return '红方块由圆盘真实接触支撑，达到原高度、速度及连续稳定时间阈值。另记松爪成功。'

def update_stage_progress(controller,evidence,stages,elapsed):
    for name in ('touching_plate','released_success','task_success'):
        if evidence.get(name): stages.setdefault(name,float(elapsed))
