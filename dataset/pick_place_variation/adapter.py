from dataset.common.pipeline import audit, reclip, prepare, pack, verify_pack
from tasks.pick_place_variation.success import collection_criterion

class PlateEvidence:
    version='single-plate-support-evidence-v1'

    def validate(self,metadata):
        if metadata.get('task_id')!='pick_place_variation' or metadata.get('schema_version')!='single-panda-pick-v1':
            raise ValueError('Expected a metric Paper A single-arm placement recording')

    def build_evidence(self,episode,config):
        from dataset.common.frame_evidence import build_frame_evidence
        self.validate(episode['metadata'])
        evidence=build_frame_evidence(episode,config)
        recording = episode['metadata'].get('config', {}).get('recording', {})
        criterion = collection_criterion(recording)
        for row,frame in zip(evidence['rows'],episode['frames'],strict=True):
            monitor=(frame.get('status') or {}).get('placement_evidence') or {}
            row['evidence']['task_semantics']={'contact':'single_arm_grasp','completion':'task_monitor'}
            row['evidence']['task_completion']={'kind':'plate_support','criterion':criterion,'monitor':monitor,
                'verified':monitor.get('criterion')==criterion and monitor.get('task_success') is True and monitor.get('on_plate') is True}
        return evidence

adapter_factory=PlateEvidence
