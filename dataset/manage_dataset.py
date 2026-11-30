"""唯一入口：单视角原件 → 自动裁剪 → Prepared → 可独立使用的数据集。

Every run has its own output. Raw recordings and historical results are
immutable. The single-view pack has an independent reader; ACT adaptation is separate.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.common import prepare_paper_dataset as pipeline
from dataset.common.curation_io import clear_input_caches, discover_episodes
from dataset.common.viewer_server import serve_viewer
from dataset.common.storage import locations
from dataset.common.curation_rules import load_config, validate_config
from dataset.common.rebuild_curation import build, sha, validate_source

POLICY = "papera-intent-aware"


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")


def write_navigation(path, value):
    """Publish navigation atomically; UTF-8 JSON readable by legacy PowerShell.

    Unicode escapes keep these small pointers ASCII-compatible, avoiding ANSI
    decoding of UTF-8 Chinese text in Windows PowerShell 5.1. Artifact writers
    and their fingerprints are deliberately unchanged.
    """
    payload = json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + '\n'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                dir=path.parent, prefix=path.name+'.', suffix='.partial', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class DatasetWorkflow:
    def __init__(self, task_id, root=ROOT, *, engineering=False):
        from tasks.registry import get
        self.task = get(task_id)
        self.root = Path(root).resolve()
        self.engineering = engineering
        self.base = self.root / ('.local/checks/pipeline' if engineering else '.')
        paths = locations(self.root, engineering=engineering)
        self.source = paths['raw'] / task_id
        self.processed = paths['processed'] / task_id
        self.output = paths['reports'] / task_id

    @property
    def processing(self):
        from tasks.stages import stage_adapter
        return stage_adapter(self.task.id, 'dataset')

    def list_runs(self, kind="curation", *, history=False):
        if kind not in ("audits", "curation"):
            raise ValueError("kind must be audits or curation")
        files = set(self.output.glob("*/manifest.json"))
        files.update((self.output / kind).glob("*/manifest.json"))
        found = []
        for p in files:
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                if not m.get("episodes") or m.get("version") != pipeline.VERSION:
                    continue
                current = m.get("selection_policy") == POLICY
                evidence = m.get("pipeline_stage") == "evidence"
                if history:
                    if current or evidence:
                        continue
                elif kind == "curation" and not current:
                    continue
                elif kind == "audits" and not evidence:
                    continue
                found.append({"path": str(p.parent.resolve()), "manifest": m,
                              "read_only": not current})
            except (OSError, ValueError):
                continue
        return sorted(found, key=lambda x: (x["manifest"].get("created_at", ""), x["path"]))

    def catalog(self):
        runs = self.list_runs()
        self.output.mkdir(parents=True, exist_ok=True)
        columns = ["run", "window_frames", "minimum_static_frames", "intent_stable_frames", "before_frames",
                   "after_frames", "episodes", "raw_frames", "kept_frames",
                   "filtered_frames", "output_directory", "training_ready"]
        temporary = self.output / "CURATION_CATALOG.csv.partial"
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for item in runs:
                p, m = Path(item["path"]), item["manifest"]
                cfg = m["config"]
                writer.writerow({
                    "run": m["run_id"], "window_frames": cfg["sa"]["window_frames"],
                    "minimum_static_frames": cfg["sa"].get("minimum_static_frames", "historical_no_confirmation"),
                    "intent_stable_frames": cfg["intent"]["stable_frames"],
                    "before_frames": cfg["context"]["before_frames"],
                    "after_frames": cfg["context"]["after_frames"],
                    **{k: m["summary"].get(k) for k in
                       ("episodes", "raw_frames", "kept_frames", "filtered_frames")},
                    "output_directory": str(p),
                    "training_ready": False,
                })
        temporary.replace(self.output / "CURATION_CATALOG.csv")
        return runs

    def _remember(self, paths):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "CURATION_CURRENT.json"
        write_navigation(path, {"selected_version": Path(paths[-1]).resolve().as_posix(),
            "recent_versions": [Path(p).resolve().as_posix() for p in paths],
            "selection_policy": POLICY, "training_ready": False})
        self.catalog()

    def reclip(self, audit_run, config=None, *, candidate=False):
        cfg = load_config(config) if not isinstance(config, dict) else validate_config(config)
        name = f"curation_{'candidate_' if candidate else ''}{stamp()}"
        output, _ = self.processing.reclip(audit_run, self.output / "curation" / name, cfg)
        if not candidate:
            self._remember([output])
        return [output]

    def _matching_audit(self, source, refs):
        expected = {(r["key"], str(Path(r["dataset_root"]).resolve()), r["episode_index"]) for r in refs}
        for item in reversed(self.list_runs("audits")):
            m = item["manifest"]
            if Path(m["source_root"]).resolve() != source or m.get("partial_scope"):
                continue
            actual = {(e["key"], str(Path(e["dataset_root"]).resolve()), e["episode_index"]) for e in m["episodes"]}
            if actual != expected:
                continue
            try:
                validate_source(item["path"], check_raw=True)
            except (OSError, ValueError):
                continue
            return Path(item["path"])
        return None

    def process(self, source=None, config=None, fresh=False, workers=2, *, candidate=False):
        cfg = load_config(config) if not isinstance(config, dict) else validate_config(config)
        clear_input_caches()
        source = Path(source).resolve() if source is not None else self.source
        refs = discover_episodes(source, engineering=self.engineering)
        if not refs:
            raise ValueError(f"没有找到可处理的已保存记录：{source}")
        from tasks.artifacts import source_contract
        contract = source_contract(refs)
        if contract["task_id"] != self.task.id: raise ValueError("Cross-task source rejected")
        original = None if fresh else self._matching_audit(source, refs)
        if original:
            print(f"原件指纹未变，复用完整性与视频检查：{original}", flush=True)
        else:
            original = self.output / "audits" / f"evidence_{stamp()}"
            manifest = self.processing.audit(source, original, config=cfg, workers=workers, engineering=self.engineering)
            if not all(e["structural_pass"] and e["video_verified"] for e in manifest["episodes"]):
                raise ValueError(f"检查未全部通过，未生成裁剪结果。查看：{original / 'summary.csv'}")
        return self.reclip(original, cfg, candidate=candidate)

    def _version(self, run, *, allow_history=False):
        run = Path(run).resolve()
        from tasks.artifacts import check_artifact
        manifest = check_artifact(run, self.task.id, self.engineering)
        if manifest.get("version") != pipeline.VERSION:
            raise ValueError("请选择裁剪或历史审核结果；Prepared是导出物，不能重新作为审核来源。")
        current = manifest.get("selection_policy") == POLICY and manifest.get("pipeline_stage") == "curation"
        if manifest.get("selection_policy") == POLICY and not current:
            raise ValueError("当前策略缺少完整curation阶段标记，不能打开或导出。")
        if not current and not allow_history:
            raise ValueError("请选择当前意图与物理证据裁剪结果；历史结果仅支持只读查看。")
        if not manifest.get("episodes"):
            raise ValueError("处理清单没有 episode。")
        for e in manifest["episodes"]:
            if sha(pipeline.inside(run, run / e["index_path"])) != e["index_sha256"]:
                raise ValueError("索引已被修改；请重新处理，不要直接编辑结果文件。")
        return run, current

    def preview(self, run=None, port=8026, *, open_browser=True, raw_root=None):
        if run is None:
            pointer = self.processed / 'CURRENT.json'
            if not pointer.is_file():
                raise ValueError('尚无完整处理数据集，请先 build，或用 --run 指定 datasets 中的版本')
            selected = json.loads(pointer.read_text(encoding='utf-8'))
            from dataset.common.training_pack import within
            run = within(self.processed, selected['path'])
            if sha(run/'manifest.json') != selected.get('manifest_sha256'):
                raise ValueError('CURRENT 对应的数据清单已变化，请明确指定完整数据版本')
        run = Path(run).resolve()
        manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('task_id') != self.task.id or bool(manifest.get('engineering_only')) != self.engineering:
            raise ValueError('数据任务或工程测试范围不匹配')
        from dataset.common.viewer_server import is_curated_export
        if (not manifest.get('complete') or
                (manifest.get('storage_contract') != 'papera-portable-dataset-v1'
                 and not is_curated_export(manifest))):
            raise ValueError('请选择完整处理数据集或包含剪辑视频的 curated export')
        serve_viewer(run, port=port, raw_root=raw_root, open_browser=open_browser)

    def build(self, *, source=None, config=None, workers=2, recorded=False):
        if recorded:
            from dataset.recorded_collection import process_recorded, prepare_recorded
            runs = process_recorded(self, source=source, config=config, workers=workers)
            prepared = prepare_recorded(self, runs, allow_recorded=True, workers=workers)
        else:
            runs = self.process(source=source, config=config, workers=workers)
            prepared = self.prepare(runs[-1])
        return self.pack(prepared)

    def prepare(self, run, review_mode='auto', output=None, *, candidate=False):
        run, _ = self._version(run)
        target = Path(output).resolve() if output is not None else self.output / "prepared" / f"prepared_{'candidate_' if candidate else ''}{stamp()}"
        self.processing.prepare(run, target, review_mode=review_mode)
        if not candidate:
            write_navigation(self.output / 'PREPARED_CURRENT.json', {
                'path': target.as_posix(), 'curation': run.as_posix(), 'review_mode': review_mode,
                'training_started': False})
        print(f"已导出 {review_mode} Prepared：{target}\n下一步使用 pack；这一步不启动训练。", flush=True)
        return target

    def pack(self, prepared, output=None, *, split_file=None, width=640, height=480,
             resume=False, continue_on_error=False, candidate=False):
        from tasks.artifacts import check_artifact
        check_artifact(prepared, self.task.id, self.engineering)
        if output is None:
            manifest = json.loads((Path(prepared) / 'manifest.json').read_text(encoding='utf-8'))
            review_mode = manifest.get('review_mode')
            if review_mode not in ('auto', 'reviewed'):
                raise ValueError('Prepared must declare its auto/reviewed selection mode')
            target = self.processed / f'{"candidate_" if candidate else ""}processed_{stamp()}'
        else:
            target = Path(output).resolve()
        if resume and split_file is None and (target/'build.json').is_file():
            source = json.loads((target/'build.json').read_text(encoding='utf-8'))['binding']['split_source']
            split_file = Path(source) if source else None
        report = self.processing.pack(prepared, target, split_file=split_file,
            width=width, height=height, resume=resume, continue_on_error=continue_on_error)
        if report.get('complete') and not candidate:
            self.select_pack(target, prepared=prepared)
        return report

    def select_pack(self, target, *, prepared=None):
        target = Path(target).resolve()
        navigation = {'path': target.as_posix(),
            'reader': 'dataset.common.training_pack.read_episode', 'training_started': False}
        if prepared is not None:
            navigation['prepared'] = Path(prepared).resolve().as_posix()
        write_navigation(self.output/'TRAINING_PACK_CURRENT.json', navigation)
        if target.is_relative_to(self.processed.resolve()):
            write_navigation(self.processed/'CURRENT.json', {
                'path': target.relative_to(self.processed.resolve()).as_posix(),
                'manifest_sha256': sha(target/'manifest.json')})

    def create_split(self, prepared):
        from dataset.splits import all_train
        m=json.loads((Path(prepared)/'manifest.json').read_text(encoding='utf-8'))
        doc=all_train(m['episodes'])
        folder=self.output/'splits';folder.mkdir(parents=True,exist_ok=True)
        path=folder/('split_'+stamp()+'.json');pipeline.write_json(path,doc)
        return path

def preview_menu(task_id=None, port=8026, *, open_browser=True):
    from tasks.registry import discover
    tasks = [t for t in discover().values() if t.manifest['status'] == 'ready']
    if task_id is None:
        for n, task in enumerate(tasks, 1): print(f'{n}. {task.id} — {task.manifest["display_name"]}')
        choice = input('选择任务编号或 task_id（0 退出）：').strip()
        if choice == '0': return
        task_id = tasks[int(choice)-1].id if choice.isdigit() and 1 <= int(choice) <= len(tasks) else choice
    workflow = DatasetWorkflow(task_id)
    print(f'原始数据：{workflow.source}\n处理数据：{workflow.processed}')
    runs = []
    for path in sorted(workflow.processed.glob('*/manifest.json')):
        try:
            manifest = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if (manifest.get('complete') and manifest.get('storage_contract') == 'papera-portable-dataset-v1'
                and manifest.get('task_id') == task_id and not manifest.get('engineering_only')):
            runs.append(path.parent)
    if not runs: raise ValueError('没有处理后的数据版本；请先 build 或下载完整处理版本到 datasets')
    for n, path in enumerate(runs, 1): print(f'{n}. {path.name}')
    selected = input('选择版本编号（回车查看 CURRENT）：').strip()
    if selected and (not selected.isdigit() or not 1 <= int(selected) <= len(runs)):
        raise ValueError('无效版本编号')
    import socket
    for actual_port in range(port, min(port + 20, 65536)):
        with socket.socket() as check:
            try:
                check.bind(('127.0.0.1', actual_port))
            except OSError:
                continue
        break
    else:
        raise ValueError('附近端口已占用，请用 --port 指定其他端口')
    if actual_port != port:
        print(f'端口 {port} 已占用，本次使用 {actual_port}。', flush=True)
    workflow.preview(runs[int(selected)-1] if selected else None, actual_port, open_browser=open_browser)


def main(argv=None):
    p=argparse.ArgumentParser(description='Task-scoped Audit -> Safe Stitch -> Prepared -> Training Pack')
    p.add_argument('--task')
    p.add_argument('--engineering',action='store_true',help='Only .local/checks/pipeline scripted-test data; never human training')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('locations');sub.add_parser('list')
    a=sub.add_parser('build',help='Automatically process, export and verify a portable dataset');a.add_argument('--source',type=Path);a.add_argument('--config',type=Path);a.add_argument('--workers',type=int,default=2);a.add_argument('--recorded-collection',action='store_true')
    a=sub.add_parser('import-recorded',help='Import an untrimmed legacy single-arm pick dataset; preserve its recorded-row targets')
    a.add_argument('--source-pack',type=Path,required=True)
    a.add_argument('--source-raw',type=Path,required=True)
    a.add_argument('--output',type=Path)
    a=sub.add_parser('process');a.add_argument('--config',type=Path);a.add_argument('--fresh',action='store_true');a.add_argument('--workers',type=int,default=2)
    a.add_argument('--source',type=Path,help='Optional complete native recording root; default datasets_raw/<task>')
    a.add_argument('--recorded-collection',action='store_true',
                   help='Explicitly group recordings that differ only in frozen gesture score thresholds; keep task/scene/camera checks')
    a=sub.add_parser('reclip');a.add_argument('--audit',type=Path,required=True);a.add_argument('--config',type=Path)
    env=json.loads((ROOT/'config/environments.json').read_text(encoding='utf-8'))
    for command in ('preview', 'preview-menu'):
        a=sub.add_parser(command)
        a.add_argument('--port',type=int,default=env.get('viewer_port',env.get('review_port',8026)))
        a.add_argument('--no-browser',action='store_true')
        if command == 'preview':
            a.add_argument('--run',type=Path);a.add_argument('--raw-root',type=Path)
    a=sub.add_parser('prepare');a.add_argument('--run',type=Path,nargs='+',required=True);a.add_argument('--review-mode',choices=['auto'],default='auto')
    a.add_argument('--recorded-collection',action='store_true',help='Validate frozen collection settings and preserve source bindings when joining')
    a.add_argument('--split-file',type=Path);a.add_argument('--output',type=Path)
    a.add_argument('--workers',type=int,default=2,help='Independent Prepared source exports, bounded to 1..4')
    a=sub.add_parser('pack');a.add_argument('--prepared',type=Path,required=True);a.add_argument('--split-file',type=Path);a.add_argument('--output',type=Path);a.add_argument('--resume',action='store_true')
    a=sub.add_parser('verify-pack');a.add_argument('--pack',type=Path,required=True)
    a=sub.add_parser('all-train',help='Create a new all-training Pack by reusing immutable caches; no recropping')
    a.add_argument('--pack',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--select',action='store_true',help='Explicitly publish the verified new Pack to CURRENT')
    args=p.parse_args(argv)
    if args.command in ('build','process','prepare') and not 1 <= args.workers <= 4:
        p.error('--workers must be within 1..4')
    if args.command in ('preview','preview-menu') and not 1 <= args.port <= 65535:
        p.error('--port must be within 1..65535')
    if args.command == 'preview-menu':
        if args.engineering: p.error('Use preview --run with --engineering; the menu is for human datasets')
        preview_menu(args.task,args.port,open_browser=not args.no_browser)
        return 0
    if not args.task: p.error('--task is required for this command')
    w=DatasetWorkflow(args.task,engineering=args.engineering)
    if args.command=='locations':print(json.dumps({'raw':str(w.source),'processed':str(w.processed),'output':str(w.output),'config':str(ROOT/'config/curation.json')},ensure_ascii=False,indent=2))
    elif args.command=='list':
        for item in w.catalog(): print(item['path'])
    elif args.command=='build':
        print(w.build(source=args.source,config=args.config,workers=args.workers,recorded=args.recorded_collection))
    elif args.command=='import-recorded':
        if args.task != 'pick_place_variation' or args.engineering:
            p.error('import-recorded supports complete human pick_place_variation exports only')
        from dataset.pick_place_variation.recorded_pack import build as import_recorded
        from dataset.common.training_pack import verify
        target = args.output or w.processed / f'processed_import_{stamp()}'
        import_recorded(args.source_pack, target, source_raw=args.source_raw)
        checked = verify(target, check_hashes=False)
        w.select_pack(target)
        print(json.dumps({'complete':True,'episodes':checked['episodes'],
            'frames':checked['frames'],'path':str(target.resolve()),'cropping_applied':False},ensure_ascii=False))
    elif args.command=='process':
        options = {'config':args.config, 'fresh':args.fresh, 'workers':args.workers}
        if args.source is not None:
            options['source'] = args.source
        if args.recorded_collection:
            from dataset.recorded_collection import process_recorded
            print(process_recorded(w,**options))
        else:
            print(w.process(**options))
    elif args.command=='reclip':
        from tasks.artifacts import check_artifact
        check_artifact(args.audit,args.task,args.engineering);print(w.reclip(args.audit,args.config))
    elif args.command=='preview':w.preview(args.run,port=args.port,open_browser=not args.no_browser,raw_root=args.raw_root)
    elif args.command=='prepare':
        if args.recorded_collection or len(args.run)>1 or args.split_file is not None:
            from dataset.recorded_collection import prepare_recorded
            print(prepare_recorded(w,args.run,review_mode=args.review_mode,output=args.output,
                split_file=args.split_file,allow_recorded=args.recorded_collection,workers=args.workers))
        else:
            print(w.prepare(args.run[0],args.review_mode,output=args.output))
    elif args.command=='pack':
        m=w.pack(args.prepared,args.output,split_file=args.split_file,resume=args.resume)
        print(json.dumps({'complete':m['complete'],'episodes':m['episode_count'],'frames':m['frame_count']},ensure_ascii=False))
    elif args.command=='all-train':
        from tasks.artifacts import check_training_pack
        from dataset.common.training_pack import repartition_all_train
        check_training_pack(args.pack,args.task,args.engineering)
        m=repartition_all_train(args.pack,args.output)
        if args.select:
            w.select_pack(args.output)
        print(json.dumps({'complete':True,'episodes':m['episode_count'],'frames':m['frame_count'],
                          'train':len(m['split']['train']),'val':0,'path':str(args.output.resolve())}))
    elif args.command=='verify-pack':
        from tasks.artifacts import check_artifact
        check_artifact(args.pack,args.task,args.engineering);m=w.processing.verify_pack(args.pack)['manifest']
        print(json.dumps({'verified':True,'task_id':m['task_id'],'episodes':m['episode_count'],'frames':m['frame_count'],'engineering_only':m['engineering_only']},ensure_ascii=False))
    return 0

if __name__=='__main__':raise SystemExit(main())
