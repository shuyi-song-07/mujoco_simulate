"""Isolated single-arm recorder/hand-guard check; never a human demonstration."""
from pathlib import Path
import json
import os
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tests/task3'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def capture(seconds=10, seed=731001, batch='frozen_v1', task='push_t', place=False):
    from rate_fixture import packet, CALIBRATION
    from simulation.mujoco.dual_arm.teleop_service import DualArmRecorder
    folder = ROOT/'.local/checks/single_arm_push_t'
    if task == 'pick_place_variation': folder = ROOT/'.local/checks/pipeline'
    args = SimpleNamespace(task=task, seed=seed,
        dataset_root=folder/'datasets'/(task if task == 'pick_place_variation' else batch)/f'smoke_{time.time_ns()}',
        no_previews=True, headless=True, port=0, diagnostics_root=folder/'diagnostics',
        operator_id='scripted-engineering', input_kind='scripted_test', max_seconds=0)
    rec = DualArmRecorder(args)
    results=[]
    try:
        rec.telemetry={'aperture_calibration':CALIBRATION,'calibrated':True}
        rec.start_recording()
        start_sim=rec.controller.data.time
        if place:
            import numpy as np
            c=rec.controller
            xy=c.data.xpos[c.object_id,:2].copy()
            goal=c.target_position[:2].copy()
            half=c.model.geom_size[c.object_geom_id,2]
            z=max(.4+half+.1034,.4+2*half+.075)+.001
            stages=[('XY_HOLD',xy,4.),('Z_OPEN',z,4.),('Z_CLOSE',z,1.8),
                    ('Z_CLOSE',.66,4.),('XY_HOLD',goal,8.),('Z_CLOSE',z+.018,4.),
                    ('Z_OPEN',z+.018,3.)]
            seconds=sum(s[2] for s in stages)
            ends=np.cumsum([s[2] for s in stages])
        for i in range(int(seconds*60)):
            began=time.monotonic()
            if i % 3 == 0 and not (place and c.task_state.value=="DONE"):
                mode='XY_HOLD'
                if 45<=i<135:
                    opening_first=task=='push_t'
                    mode='Z_OPEN' if (i<90)==opening_first else 'Z_CLOSE'
                delta=[.0004 if mode=='XY_HOLD' and (100<i<160 or 350<i<410) else 0.,0.,0.]
                if place:
                    mode,target,_=stages[int(np.searchsorted(ends,i/60,side='right'))]
                    change=np.zeros(3)
                    pose=c.left.command_position
                    if mode=='XY_HOLD':
                        change[:2]=target-pose[:2]
                    else:
                        change[2]=target-pose[2]
                    delta=(change*min(1.,.004/max(np.linalg.norm(change),1e-10))).tolist()
                p=packet(i, modes=(mode,mode))
                now=time.time()*1000
                p.update(session=rec.session,control_epoch=rec.control_epoch,sentAt=now,
                         interaction_modes=[mode],release_intent=[mode=='Z_OPEN'])
                if rec.controller.fixed_closed_gripper:
                    p['widths_m'] = [0.]
                else:
                    del p['widths_m']
                p['delta_task_m']={'left':delta}
                m=p['telemetry']['recognition_result']['measurement']
                m['hands']=[h for h in m['hands'] if h.get('bound_side')=='left']
                m.update(source_session=rec.session,source_control_epoch=rec.control_epoch,
                         capture_epoch_ms=now,recognition_epoch_ms=now)
                rec.latest_observation={'measurement':m,'received_at_ms':now}
                rec.diagnostic('hand_measurement',measurement=m,schema_valid=True,received_at_ms=now)
                rec.handle(p);results.append(rec._execution_result)
            rec.controller.step(1/60);rec.tick+=1;rec.capture();rec.controller.consume_gripper_event()
            if place and rec.episode_end: break
            time.sleep(max(0,1/60-(time.monotonic()-began)))
        frames=rec.frames;span=rec.controller.data.time-start_sim
        outcome='success' if place else 'failure'
        rec.save_recording(outcome)
        report={'dataset':str(rec.roots[outcome]),'input_kind':'scripted_test',
            'frames':frames,'sim_span_s':span,'expected_intervals':round(span*30),
            'accepted':sum(bool(r and r.get('accepted')) for r in results),
            'rejections':sorted({str(r.get('reason')) for r in results if r and not r.get('accepted')}),
            'outcome':outcome,'scripted_placement_success':place}
        (folder/f'capture_report_{seed}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
        return report
    finally:
        rec.close()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=10)
    parser.add_argument('--seed',type=int,default=731001)
    parser.add_argument('--sessions',type=int,choices=(1,2),default=1)
    parser.add_argument('--batch',default='frozen_v1')
    parser.add_argument('--task', choices=('push_t','pick_place_variation'),default='push_t')
    parser.add_argument('--place',action='store_true',help='Complete a scripted contact-based plate placement')
    args=parser.parse_args()
    if args.place and args.task!='pick_place_variation': parser.error('--place requires pick_place_variation')
    if not args.batch.isidentifier():parser.error('batch must be a simple directory name')
    reports=[capture(args.seconds,args.seed+i,args.batch,args.task,args.place) for i in range(args.sessions)]
    (ROOT/'.local/checks/pipeline'/f'{args.task}_capture_report.json' if args.task!='push_t' else ROOT/'.local/checks/single_arm_push_t/capture_report.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
