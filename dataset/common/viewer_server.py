"""Read-only local viewer for a completed, portable processed dataset."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import mimetypes
import math
from pathlib import Path, PurePosixPath
import re
import socket
from urllib.parse import urlsplit
import webbrowser

from .storage import resolve_raw, source_id
from .training_pack import within

WEB = Path(__file__).resolve().parents[1] / 'viewer'


def is_curated_export(manifest):
    return (manifest.get('version') == 'papera-curated-export-collection-v1'
            and manifest.get('pipeline_stage') == 'curated_export_collection')


def recorded_gestures(row, arms):
    """Expose observation-aligned records, never infer a gesture from robot actions."""
    auxiliary = row.get('auxiliary')
    auxiliary = auxiliary if isinstance(auxiliary, dict) else {}
    result = {}
    for arm in arms:
        hand = auxiliary.get(arm)
        hand = hand if isinstance(hand, dict) else {}
        result[arm] = {key: hand.get(key) for key in ('category', 'reason')}
    return result


class ViewerStore:
    def __init__(self, root, raw_root=None):
        self.root = Path(root).resolve()
        self.raw_root = Path(raw_root).resolve() if raw_root else None
        content = (self.root / 'manifest.json').read_bytes()
        self.manifest_digest = hashlib.sha256(content).hexdigest()
        self.manifest = json.loads(content)
        m = self.manifest
        self.curated_export = is_curated_export(m)
        if (m.get('pipeline_stage') != 'training_pack' and not self.curated_export
                or not m.get('complete') or not m.get('episodes')):
            raise ValueError('请选择构建完成的处理数据集；先运行 build 生成数据与视频')
        self.episodes = m['episodes']
        if self.curated_export:
            # Adapt only the viewer's in-memory fields; this is not a Training Pack conversion.
            self.episodes = []
            for ep in m['episodes']:
                sources = [s for s in ep['video_sources'] if s['camera'] == 'oblique']
                if len(sources) != 1:
                    raise ValueError('剪辑导出必须明确提供一个 oblique 原片来源')
                self.episodes.append({**ep, 'frames': ep['kept_frames'],
                    'source_video': sources[0], 'processed_video': {'path': ep['cut_video_path']}})
        self.rows = {}
        self.validated = {}

    def check_file(self, path, record):
        path = Path(path)
        stat = path.stat()
        identity = (str(path), stat.st_size, stat.st_mtime_ns)
        if self.validated.get(identity) != record['sha256']:
            if stat.st_size != record['size']:
                raise ValueError('文件与当前数据版本不一致')
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != record['sha256']:
                raise ValueError('文件与当前数据版本不一致')
            self.validated[identity] = record['sha256']
        return path

    def episode(self, number):
        if not 0 <= number < len(self.episodes):
            raise KeyError('示范不存在')
        if hashlib.sha256((self.root / 'manifest.json').read_bytes()).hexdigest() != self.manifest_digest:
            raise ValueError('数据版本已变化，请重启观看页面')
        return self.episodes[number]

    def package_file(self, number, relative):
        ep = self.episode(number)
        if self.curated_export:
            path = within(self.root, relative)
            if relative == ep['index_path']:
                return self.check_file(path, {'sha256': ep['index_sha256'], 'size': path.stat().st_size})
            if relative == ep['processed_video']['path']:
                # This export format has no cut-video digest; do not fabricate one.
                if not path.is_file():
                    raise FileNotFoundError('剪辑导出的视频不存在')
                return path
            raise ValueError('剪辑导出未声明这个观看文件')
        matches = [f for f in ep['files'] if source_id(f['path']) == source_id(relative)]
        if len(matches) != 1:
            raise ValueError('数据文件没有版本校验记录')
        return self.check_file(within(self.root, relative), matches[0])

    def raw_video(self, number):
        ep = self.episode(number)
        source = ep['source_video']
        if self.manifest.get('version') == 'papera-recorded-row-training-pack-v1':
            return self.package_file(number, source['path'])
        path = resolve_raw(source['path'])
        if self.raw_root is not None:
            original = PurePosixPath(source_id(source['path']))
            dataset = PurePosixPath(source_id(ep['source_ref']['dataset_root']))
            relative = original.relative_to(dataset)
            path = within(self.raw_root, PurePosixPath(dataset.name) / relative)
        if not path.is_file():
            return None
        records = [f for f in ep['source_fingerprints'] if source_id(f['path']) == source_id(source['path'])]
        if len(records) != 1:
            raise ValueError('原始视频缺少来源校验')
        return self.check_file(path, records[0])

    def media(self, number, kind):
        if kind == 'raw':
            path = self.raw_video(number)
            if path is None:
                raise FileNotFoundError('未提供原始视频')
            return path
        ep = self.episode(number)
        return self.package_file(number, ep['processed_video']['path'])

    def index(self, number):
        ep = self.episode(number)
        from tasks.data_schema import schema_for
        schema = schema_for(self.manifest)
        source = ep['source_video']
        if (not math.isfinite(source['fps']) or source['fps'] <= 0 or
                not math.isfinite(source['start_s']) or source['start_s'] < 0):
            raise ValueError('视频帧率或起始时间无效')
        path = self.package_file(number, ep['index_path'])
        if number not in self.rows:
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            if not rows or [r['raw_frame_index'] for r in rows] != list(range(len(rows))):
                raise ValueError('原始帧索引缺失、重复或乱序')
            if any(type(r.get('keep')) is not bool for r in rows):
                raise ValueError('帧保留标记无效')
            kept = [r['raw_frame_index'] for r in rows if r['keep']]
            if not kept or len(kept) != ep['frames']:
                raise ValueError('保留帧数与数据集不一致')
            self.rows[number] = rows
        rows = self.rows[number]
        return {'rows': [{**{k: row.get(k) for k in ('raw_frame_index', 'original_time_s', 'keep',
                'state_recorded', 'action_recorded', 'control_epoch', 'session', 'source_episode',
                'train_sequence_id')}, 'gestures': recorded_gestures(row, schema.arm_order)} for row in rows],
                'frame_map': [r['raw_frame_index'] for r in rows if r['keep']],
                'fps': ep['source_video']['fps'], 'raw_start_s': ep['source_video']['start_s'],
                'raw_available': self.raw_video(number) is not None,
                'state_names': schema.state_names,
                'action_names': schema.action_names, 'arm_order': list(schema.arm_order)}

    def listing(self):
        return {'task_id': self.manifest['task_id'], 'version': self.root.name,
                'engineering_only': bool(self.manifest.get('engineering_only')),
                'episodes': [{'key': e['key'], 'frames': e['frames']} for e in self.episodes]}


def byte_range(header, length):
    if not header:
        return 0, length - 1, False
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()):
        raise ValueError('Invalid Range')
    a, b = match.groups()
    if not a:
        if int(b) <= 0: raise ValueError('Invalid suffix')
        start, end = max(0, length - int(b)), length - 1
    else:
        start, end = int(a), min(length - 1, int(b) if b else length - 1)
    if start >= length or end < start:
        raise ValueError('Range outside file')
    return start, end, True


def make_viewer_server(root, host='127.0.0.1', port=8026, *, raw_root=None):
    if host not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Local viewer must bind to loopback')
    store = ViewerStore(root, raw_root)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def json(self, value, status=200):
            payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def file(self, path):
            size = path.stat().st_size
            try:
                start, end, partial = byte_range(self.headers.get('Range'), size)
            except ValueError:
                self.send_response(416); self.send_header('Content-Range', f'bytes */{size}'); self.end_headers(); return
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if partial: self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            with path.open('rb') as stream:
                stream.seek(start); remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(remaining, 256 * 1024))
                    if not chunk: break
                    self.wfile.write(chunk); remaining -= len(chunk)

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path in ('/', '/index.html', '/app.js', '/style.css', '/frame_metrics.js'):
                    self.file(WEB / ('index.html' if path == '/' else path[1:]))
                elif path == '/api/manifest':
                    self.json(store.listing())
                elif match := re.fullmatch(r'/api/episode/(\d+)', path):
                    self.json(store.index(int(match[1])))
                elif match := re.fullmatch(r'/media/(\d+)/(raw|processed)', path):
                    self.file(store.media(int(match[1]), match[2]))
                else:
                    self.json({'error': '页面不存在'}, 404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except (KeyError, FileNotFoundError) as exc:
                self.json({'error': str(exc)}, 404)
            except (OSError, ValueError) as exc:
                self.json({'error': str(exc)}, 409)

        def do_POST(self):
            self.json({'error': '观看页面不支持人工审核或修改数据'}, 405)

    server_class = ThreadingHTTPServer
    if host == '::1':
        class IPv6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6
        server_class = IPv6Server
    server = server_class((host, port), Handler)
    server.store = store
    return server


def serve_viewer(root, port=8026, *, raw_root=None, open_browser=False):
    server = make_viewer_server(root, port=port, raw_root=raw_root)
    url = f'http://127.0.0.1:{server.server_port}/'
    print(f'本地裁剪观看页面：{url}\n数据版本：{Path(root).resolve()}', flush=True)
    if open_browser: webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
