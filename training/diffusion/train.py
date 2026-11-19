"""Train a visual Diffusion Policy from the project's formal Training Pack.

No raw-data reconstruction or second Safe Stitch decision occurs here.
Default validation checks formats and causal interfaces; --full-verify also
hashes the Pack. ACT, teleoperation and Dataset curation are independent.
"""
from __future__ import annotations

import argparse
import copy
from training.protocol import VERSION as PROTOCOL, fixed_last, validate_training_data, record as protocol_record
import hashlib
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from importlib.metadata import version as package_version
import json
import math
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from diffusers.optimization import get_cosine_schedule_with_warmup

from training.act.train import (StatefulBatchSampler, atomic_checkpoint,
    move_batch, precision_context, rng_state, restore_rng, reconcile_resume_logs)
from training.diffusion.model import DiffusionConfig, DiffusionPolicy, IMPLEMENTATION
from training.diffusion.data import DiffusionDataset, prepare_data, restore_data
from training.diffusion.official.ema_model import EMAModel
from training.diffusion.candidates import (run_signature, candidate_due,
    retain_candidate, reconcile_resume_candidates)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_VERSION = 'papera-diffusion-official-checkpoint-v2'
DEFAULT_EMA = {'update_after_step': 0, 'inv_gamma': 1.0, 'power': .75,
               'min_value': 0.0, 'max_value': .9999}


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def validate_config(config):
    from training.vision.config import validate_experiment
    validate_experiment(config)
    variant = config.get('variant', config['model'].get('variant', 'baseline'))
    if variant not in ('baseline', 'gesture') or config['model'].get('variant', variant) != variant:
        raise ValueError('Diffusion variant must be consistent: baseline or gesture')
    candidate_every = config.get('candidate_save_every')
    if candidate_every is not None and (type(candidate_every) is not int or candidate_every < 1):
        raise ValueError('candidate_save_every must be null or a positive integer')
    for name in ('steps', 'batch_size', 'cpu_threads', 'validation_every', 'save_every', 'log_every'):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name in ('num_workers', 'warmup_steps', 'validation_sample_batches'):
        if type(config[name]) is not int or config[name] < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    limit = config['validation_batches']
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('validation_batches must be null (all) or a positive integer')
    if limit is not None and config['validation_sample_batches'] > limit:
        raise ValueError('validation_sample_batches cannot exceed validation_batches')
    if not math.isfinite(config['learning_rate']) or config['learning_rate'] <= 0:
        raise ValueError('learning_rate must be finite and positive')
    clip = config['gradient_clip_norm']
    if clip is not None and (isinstance(clip, bool) or not isinstance(clip, (int, float))
                            or not math.isfinite(clip) or clip <= 0):
        raise ValueError('gradient_clip_norm must be null (official default) or finite and positive')
    if not math.isfinite(config['weight_decay']) or config['weight_decay'] < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    if 'ema_decay' in config or 'minimum_lr_fraction' in config:
        raise ValueError('Legacy local DP config: use the official ema object and cosine schedule to zero')
    validate_ema_config(config.get('ema'))
    if len(config['betas']) != 2 or any(not math.isfinite(b) or not 0 <= b < 1 for b in config['betas']):
        raise ValueError('AdamW betas must contain two values in [0,1)')
    if config['precision'] not in ('fp32', 'bf16') or config['device'] not in ('cpu', 'cuda'):
        raise ValueError('Use device=cpu|cuda and precision=fp32|bf16')
    if len(config['image_size']) != 2 or any(type(v) is not int or v < 32 for v in config['image_size']):
        raise ValueError('image_size must be [width,height], each >=32')
    return config


def validate_ema_config(values):
    if not isinstance(values, dict) or set(values) != set(DEFAULT_EMA):
        raise ValueError(f'ema must contain exactly {sorted(DEFAULT_EMA)}')
    if type(values['update_after_step']) is not int or values['update_after_step'] < 0:
        raise ValueError('ema.update_after_step must be a nonnegative integer')
    for name in ('inv_gamma', 'power', 'min_value', 'max_value'):
        if (isinstance(values[name], bool) or not isinstance(values[name], (int, float))
                or not math.isfinite(values[name])):
            raise ValueError(f'ema.{name} must be finite')
    if values['inv_gamma'] <= 0 or values['power'] <= 0:
        raise ValueError('ema.inv_gamma and ema.power must be positive')
    if not 0 <= values['min_value'] <= values['max_value'] < 1:
        raise ValueError('ema requires 0 <= min_value <= max_value < 1')
    return dict(values)


class EMA(EMAModel):
    """Official EMA math with explicit, fully resumable scheduler state.

    The upstream class owns the update implementation unchanged. Model weights
    remain in the checkpoint's separate ``ema`` field.
    """
    def __init__(self, model, config=None):
        self.config = validate_ema_config(DEFAULT_EMA if config is None else config)
        super().__init__(copy.deepcopy(model), **self.config)

    @property
    def model(self):
        return self.averaged_model

    @property
    def updates(self):
        return self.optimization_step

    def update(self, model):
        self.step(model)

    def state_dict(self):
        return {'config': dict(self.config), 'optimization_step': self.optimization_step,
                'decay': self.decay}

    def load_state_dict(self, state):
        if state.get('config') != self.config:
            raise ValueError('Official EMA checkpoint configuration differs')
        step, decay = state.get('optimization_step'), state.get('decay')
        if (type(step) is not int or step < 0 or isinstance(decay, bool)
                or not isinstance(decay, (int, float)) or not math.isfinite(decay)
                or not 0 <= decay <= self.config['max_value']):
            raise ValueError('Invalid official EMA scheduler state')
        self.optimization_step, self.decay = step, float(decay)


def seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)


@lru_cache(maxsize=16)
def _official_lr_callback(warmup_steps, steps):
    # Expose the actual library callback for the shared diagnostic entry. The
    # training optimizer below uses the official scheduler directly.
    optimizer = torch.optim.SGD([torch.zeros((), requires_grad=True)], lr=1.)
    return get_cosine_schedule_with_warmup(optimizer, warmup_steps, steps).lr_lambdas[0]


def learning_rate_factor(step, config):
    return _official_lr_callback(config['warmup_steps'], config['steps'])(step)


@torch.no_grad()
def validate(model, loader, normalizer, device, config):
    """Fixed noise/timesteps make repeated EMA validation comparable."""
    model.eval()
    noise_rng = torch.Generator(device=device).manual_seed(config['seed'] + 100)
    sample_rng = torch.Generator(device=device).manual_seed(config['seed'] + 200)
    squared_error, valid_elements = 0., 0
    absolute_error, sample_elements = 0., 0
    sampled_physical = {'position_abs_m': 0., 'rotation_abs_rad': 0., 'aperture_abs_m': 0.}
    physical_counts = dict.fromkeys(sampled_physical, 0)
    batches = 0
    gesture_sum, gesture_count = 0., 0
    arms = model.config.action_dim // 7
    gesture_confusion = torch.zeros(arms, 3, 3, dtype=torch.long)
    for i, batch in enumerate(loader):
        if config['validation_batches'] is not None and i >= config['validation_batches']:
            break
        b = move_batch(batch, device)
        count = int((~b['is_pad']).sum()) * model.config.action_dim
        with precision_context(device, config['precision']):
            losses = model.compute_loss(b['images'], b['state'], b['action'], b['is_pad'],
                generator=noise_rng, **gesture_arguments(model, b))
            if i < config['validation_sample_batches']:
                prediction = model.predict_action(b['images'], b['state'], generator=sample_rng)
        squared_error += float(losses['noise_mse']) * count
        valid_elements += count
        batches += 1
        if 'gesture_count' in losses:
            gesture_sum += float(losses['gesture_sum'])
            gesture_count += int(losses['gesture_count'])
            gesture_confusion += losses['gesture_confusion'].cpu()
        if i < config['validation_sample_batches']:
            mask = (~b['is_pad'])[..., None].expand_as(prediction)
            absolute_error += float((prediction.float() - b['action']).abs()[mask].sum())
            sample_elements += int(mask.sum())
            pred = normalizer.decode_action(prediction.float().cpu().numpy())
            target = normalizer.decode_action(b['action'].float().cpu().numpy())
            valid = ~b['is_pad'].cpu().numpy()
            for name, axes in (('position_abs_m', (0, 1, 2)),
                               ('rotation_abs_rad', (3, 4, 5)),
                               ('aperture_abs_m', (6,))):
                columns = [7 * arm + axis for arm in range(arms) for axis in axes]
                error = pred[..., columns] - target[..., columns]
                if name == 'rotation_abs_rad':
                    error = (error + np.pi) % (2 * np.pi) - np.pi
                sampled_physical[name] += float(np.abs(error)[valid].sum())
                physical_counts[name] += int(valid.sum()) * len(columns)
    if not valid_elements:
        raise ValueError('Validation has no valid action targets')
    result = {'noise_mse': squared_error / valid_elements, 'batches': batches,
              'valid_action_elements': valid_elements, 'ema': True,
              'validation_batch_limit': config['validation_batches']}
    if sample_elements:
        result['sample_action_l1_normalized'] = absolute_error / sample_elements
        result.update({key: value / physical_counts[key] for key, value in sampled_physical.items()})
    if model.config.variant == 'gesture':
        result.update(gesture_loss=gesture_sum/max(1, gesture_count),
            gesture_valid_hands=gesture_count, gesture_confusion=gesture_confusion.tolist(),
            gesture_accuracy=float(gesture_confusion.diagonal(dim1=1, dim2=2).sum())/max(1, gesture_count),
            gesture_weight=model.config.gesture_weight)
    if not all(math.isfinite(value) for value in result.values() if isinstance(value, float)):
        raise FloatingPointError('Nonfinite validation metric')
    return result


def model_config(config):
    values = dict(config['model'])
    values['image_size'] = tuple(config['image_size'])
    values['variant'] = config.get('variant', values.get('variant', 'baseline'))
    if values.get('backbone_weights'):
        values['backbone_weights'] = str(resolve(values['backbone_weights']))
    values['down_dims'] = tuple(values['down_dims'])
    return DiffusionConfig(**values)


def gesture_arguments(model, batch):
    """Labels enter only the training auxiliary loss, never predict_action."""
    if model.config.variant == 'gesture':
        return {'gesture': batch['gesture'], 'gesture_mask': batch['gesture_mask']}
    return {}


def snapshot_sources(output):
    paths = [ROOT/'training/diffusion'/name for name in ('model.py', 'data.py', 'train.py', 'schedule.py', 'candidates.py')]
    paths += [ROOT/'training/gesture_auxiliary.py']
    from training.vision.config import source_paths
    paths += source_paths('diffusion')
    paths += sorted(path for path in (ROOT/'training/diffusion/official').rglob('*')
                    if path.is_file() and '__pycache__' not in path.parts
                    and path.suffix != '.pyc')
    paths.append(ROOT/'training/protocol.py')
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = output/'source_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = path.read_bytes()
        target.write_bytes(content)
        hashes[relative.as_posix()] = hashlib.sha256(content).hexdigest()
    return hashes


def data_config(config):
    return {**config['model'], 'image_size': config['image_size']}


def append_metrics(output, writer, event, step, values):
    record = {'event': event, 'step': step, **values}
    with (output / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
    for key, value in values.items():
        if isinstance(value, (float, int)):
            writer.add_scalar(f'{event}/{key}', value, step)
    return record


def run(config, pack, task_id, *, output=None, resume=None, engineering=False,
        full_verify=False, stop_after=None, check_only=False):
    config = copy.deepcopy(config)
    if resume is None:
        from tasks.registry import get
        from tasks.stages import stage_adapter
        task = get(task_id)
        config = stage_adapter(task, 'training').configure_defaults(config, task, 'diffusion')
    if resume is None and not engineering:
        config.setdefault("experiment_protocol", PROTOCOL)
    config = validate_config(config)
    torch.set_num_threads(config['cpu_threads'])
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError('stop_after must be a positive number of updates')
    pack = resolve(pack)
    checkpoint = None
    if resume:
        checkpoint = torch.load(resolve(resume), map_location='cpu', weights_only=False)
        if checkpoint.get('version') != CHECKPOINT_VERSION or checkpoint.get('task_id') != task_id:
            raise ValueError('Checkpoint requires the official-core DP v2 architecture; older local DP weights cannot resume')
        if (checkpoint['config'] != config or Path(checkpoint['pack_path']) != pack
                or bool(checkpoint['engineering']) != bool(engineering)):
            raise ValueError('Resume requires the frozen config, Pack path and data scope')
        binding = restore_data(checkpoint['data_binding'], check_hashes=full_verify)
    else:
        binding = prepare_data(pack, task_id, data_config(config),
                               check_hashes=full_verify, engineering=engineering)
    validate_training_data(config, binding, engineering=engineering)
    mc = model_config(config)
    if (mc.state_dim, mc.action_dim) != (binding['state_dim'], binding['action_dim']):
        raise ValueError('DP model dimensions differ from the frozen Pack schema')
    train = DiffusionDataset(binding, split='train')
    heldout = None if fixed_last(config) else DiffusionDataset(binding, split='val')
    try:
        first = train[0]
        contract = {'task_id': task_id, 'pack_path': str(pack),
                    'images': list(first['images'].shape), 'state': list(first['state'].shape),
                    'action': list(first['action'].shape), 'padding': list(first['is_pad'].shape),
                    'train_windows': len(train), 'validation_windows': (len(heldout) if heldout is not None else 0),
                    'validation_level': 'full_hashes' if full_verify else 'format_and_interfaces'}
        if check_only:
            print(json.dumps(contract, ensure_ascii=False, indent=2), flush=True)
            return contract
        device = torch.device(config['device'])
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; select device=cpu in an engineering config')
        if device.type == 'cuda' and config['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 is unavailable; use precision=fp32')
        seed(config['seed'])
        from training.vision.config import provenance as vision_provenance, verify_provenance as verify_vision
        visual_record = None
        if mc.vision is not None:
            if resume:
                visual_record = checkpoint["vision_provenance"]
                verify_vision(visual_record, mc.vision, "diffusion")
            else:
                visual_record = vision_provenance(mc.vision, mc.backbone_weights, "diffusion")
        model = DiffusionPolicy(mc, load_pretrained=not (resume and mc.vision is not None)).to(device)
        ema = EMA(model, config['ema'])
        parameters = ([p for p in model.parameters() if p.requires_grad] if mc.vision is not None else model.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'],
            betas=tuple(config['betas']), weight_decay=config['weight_decay'])
        scheduler = get_cosine_schedule_with_warmup(optimizer, config['warmup_steps'], config['steps'])
        sampler = StatefulBatchSampler(len(train), config['batch_size'], config['seed'], prefetch_safe=True)
        loader_rng = torch.Generator().manual_seed(config['seed'] + 1)
        options = {'num_workers': config['num_workers'], 'pin_memory': device.type == 'cuda', 'generator': loader_rng}
        if config['num_workers']:
            options.update(multiprocessing_context='spawn', persistent_workers=True, prefetch_factor=2)
        train_loader = DataLoader(train, batch_sampler=sampler, **options)
        val_loader = (DataLoader(heldout, batch_size=config['batch_size'], shuffle=False,
                               num_workers=0, pin_memory=device.type == 'cuda',
                               generator=torch.Generator().manual_seed(config['seed'] + 2)) if heldout is not None else None)
        step, best, elapsed_offset = 0, math.inf, 0.
        if resume:
            model.load_state_dict(checkpoint['model'])
            ema.model.load_state_dict(checkpoint['ema'])
            ema.load_state_dict(checkpoint['ema_state'])
            if ema.updates != checkpoint['step'] or checkpoint['ema_updates'] != ema.updates:
                raise ValueError('Official EMA update count differs from the optimizer checkpoint')
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            sampler.load_state_dict(checkpoint['sampler'])
            loader_rng.set_state(checkpoint['loader_generator'].cpu())
            step, best = checkpoint['step'], checkpoint['best_noise_mse']
            elapsed_offset = checkpoint.get('elapsed_s', 0.)
            output = resolve(resume).parent.parent
            reconcile_resume_logs(output, step)
            sources = checkpoint.get('source_sha256', {})
        else:
            output_root = resolve(config['output_root']) / task_id / 'diffusion'
            if config.get('experiment_id'):
                output_root = output_root / config['experiment_id']
            output = resolve(output) if output else output_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            if engineering and not output.resolve().is_relative_to((ROOT / '.local/checks').resolve()):
                if output.is_relative_to(resolve(config['output_root'])):
                    output = ROOT / '.local/checks/diffusion' / output.name
                else:
                    raise ValueError('Engineering outputs must be inside .local/checks')
            output.mkdir(parents=True, exist_ok=False)
            (output / 'checkpoints').mkdir()
            sources = snapshot_sources(output)
            write_json(output / 'config.json', config)
            write_json(output / 'data_binding.json', dict(binding))
            write_json(output / 'run.json', {'algorithm': 'diffusion_policy', 'version': CHECKPOINT_VERSION,
                'task_id': task_id, 'pack_path': str(pack), 'engineering': engineering,
                'model_config': asdict(mc), 'config': config, 'contract': contract,
                'variant': mc.variant, 'source_sha256': sources,
                **({'vision_provenance': visual_record} if visual_record is not None else {}),
                'runtime': {'python': sys.version, 'executable': sys.executable,
                    'torch': str(torch.__version__), 'device': str(device),
                    'implementation': IMPLEMENTATION,
                    'official_commit': json.loads((ROOT/'training/diffusion/official/SOURCE.json').read_text(encoding='utf-8'))['commit'],
                    'packages': {name: package_version(name) for name in ('diffusers', 'robomimic', 'einops')},
                    'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None},
                'checkpoint_selection': 'completed_last_ema' if fixed_last(config) else 'historical_validation_best',
                'experiment_protocol': protocol_record(config) if fixed_last(config) else None,
                'closed_loop_verified': False})
        candidate_signature = run_signature(output, task_id, pack, config, sources)
        if resume:
            if checkpoint.get('candidate_signature', candidate_signature) != candidate_signature:
                raise ValueError('DP checkpoint candidate identity differs from its frozen run')
            reconcile_resume_candidates(output, candidate_signature, step)
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output / 'tensorboard'), purge_step=step if resume else None)
        print(f'Diffusion Policy | train={len(train)}, val={(len(heldout) if heldout is not None else 0)} windows | output={output}', flush=True)
        steps_per_epoch = math.ceil(len(train) / config['batch_size'])
        print(f"预算 {config['steps']} 次更新，约 {config['steps']/steps_per_epoch:.2f} 轮；每轮 {steps_per_epoch} 步。", flush=True)
        print('固定预算 Last EMA；无验证选点。Ctrl+C 在完整更新后保存恢复点。' if fixed_last(config)
              else '历史验证选点协议。Ctrl+C 保存恢复点。', flush=True)
        iterator = iter(train_loader)
        if checkpoint:
            # Iterator construction consumes a worker seed; restore training RNG afterwards.
            loader_rng.set_state(checkpoint['loader_generator'].cpu())
            restore_rng(checkpoint['rng'])
            del checkpoint
        start = time.perf_counter()
        start_step = step
        status = 'failed'
        stop_requested = False
        previous_handler = None

        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        # Defer Ctrl+C until a complete optimizer/sampler update. A checkpoint
        # cannot represent half an update or an already-prefetched batch.
        import threading
        if threading.current_thread() is threading.main_thread():
            previous_handler = signal.signal(signal.SIGINT, request_stop)

        def save(name):
            atomic_checkpoint(output / 'checkpoints' / name, {
                'version': CHECKPOINT_VERSION, 'algorithm': 'diffusion_policy',
                'task_id': task_id, 'pack_path': str(pack), 'config': config,
                'data_binding': dict(binding), 'model_config': asdict(mc),
                'engineering': engineering, 'step': step, 'best_noise_mse': best,
                'source_sha256': sources,
                **({'vision_provenance': visual_record} if visual_record is not None else {}),
                'candidate_signature': candidate_signature,
                'model': model.state_dict(), 'ema': ema.model.state_dict(), 'ema_updates': ema.updates,
                'ema_state': ema.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'sampler': sampler.state_dict(), 'rng': rng_state(),
                'loader_generator': loader_rng.get_state(),
                'elapsed_s': elapsed_offset + time.perf_counter() - start,
                'closed_loop_verified': False})

        try:
            model.train()
            while step < config['steps']:
                batch = move_batch(next(iterator), device)
                optimizer.zero_grad(set_to_none=True)
                with precision_context(device, config['precision']):
                    losses = model.compute_loss(batch['images'], batch['state'], batch['action'], batch['is_pad'],
                        **gesture_arguments(model, batch))
                loss = losses['loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite diffusion loss')
                loss.backward()
                if config['gradient_clip_norm'] is None:
                    norm = torch.nn.utils.get_total_norm(
                        [p.grad for p in model.parameters() if p.grad is not None], error_if_nonfinite=True)
                else:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                ema.update(model)
                sampler.mark_consumed()
                step += 1
                if step == 1 or step % config['log_every'] == 0:
                    values = {'noise_mse': float(losses['noise_mse'].detach()),
                              'lr': optimizer.param_groups[0]['lr'], 'gradient_norm': float(norm),
                              'epoch': sampler.state_dict()['epoch'],
                              'elapsed_s': elapsed_offset + time.perf_counter() - start}
                    if 'gesture_count' in losses:
                        values.update(total_loss=float(loss.detach()), gesture_loss=float(losses['gesture_loss'].detach()),
                            gesture_valid_hands=int(losses['gesture_count']), gesture_weight=mc.gesture_weight)
                    append_metrics(output, writer, 'train', step, values)
                    print(f"step {step}/{config['steps']} noise_mse={values['noise_mse']:.6f}", flush=True)
                final_update = (step == config['steps'] or stop_requested
                                or (stop_after is not None and step - start_step >= stop_after))
                validation_record = None
                if val_loader is not None and (step % config['validation_every'] == 0 or final_update):
                    metrics = validate(ema.model, val_loader, train.normalizer, device, config)
                    validation_record = append_metrics(output, writer, 'validation', step, metrics)
                    if metrics['noise_mse'] < best:
                        best = metrics['noise_mse']
                        save('best.pt')
                    print(f"validation step={step} EMA noise_mse={metrics['noise_mse']:.6f} best={best:.6f}", flush=True)
                if step % config['save_every'] == 0 or final_update or candidate_due(config, step):
                    save('last.pt')
                retain_candidate(output, save, config, step, candidate_signature, validation_record)
                if final_update:
                    break
            status = ('complete' if step >= config['steps'] else 'interrupted' if stop_requested
                      else 'stopped_after_requested_updates')
            if stop_requested:
                print('已在完整更新后保存 last.pt，可使用 --resume 继续。', flush=True)
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGINT, previous_handler)
            writer.close()
            write_json(output / 'completion.json', {'status': status, 'step': step,
                'budget_steps': config['steps'],
                'experiment_protocol': protocol_record(config) if fixed_last(config) else None,
                'final_checkpoint': 'checkpoints/last.pt' if fixed_last(config) and status == 'complete' else None,
                'best_noise_mse': best if math.isfinite(best) else None,
                'elapsed_s': elapsed_offset + time.perf_counter() - start,
                'engineering': engineering, 'closed_loop_verified': False})
            # DataLoader workers hold their own memory maps on Windows.
            if getattr(train_loader, '_iterator', None) is not None:
                train_loader._iterator._shutdown_workers()
        return output
    finally:
        train.close()
        if heldout is not None:
            heldout.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--variant', choices=('baseline', 'gesture'),
                        help='Optional training-only gesture auxiliary head; inference remains RGB/state only')
    parser.add_argument('--pack', type=Path, help='Explicit formal Training Pack directory; never a Raw/merged export')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--steps', type=int, help='Total optimizer updates for a new run')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path, help='Exact checkpoints/last.pt; restores frozen config')
    parser.add_argument('--engineering', action='store_true', help='Read explicitly scripted engineering Pack')
    parser.add_argument('--full-verify', action='store_true', help='Also verify file hashes; slower, optional')
    parser.add_argument('--check-only', action='store_true', help='Check data tensors and sequence interfaces; no training')
    parser.add_argument('--stop-after', type=int, help='Stop after N additional updates and save; budget unchanged')
    args = parser.parse_args(argv)
    from tasks.stages import stage_adapter
    stage_adapter(args.task, 'training').validate_model('diffusion')
    if args.resume:
        if args.output or args.steps is not None or args.config:
            parser.error('--resume reads its frozen config; do not combine with --output/--steps/--config')
        if args.resume.name != 'last.pt':
            parser.error('Resume from checkpoints/last.pt; best.pt is intended for inference')
        saved = json.loads((resolve(args.resume).parent.parent / 'run.json').read_text(encoding='utf-8'))
        if saved.get('version') != CHECKPOINT_VERSION:
            parser.error('Expected official-core DP v2; historical local DP weights cannot resume in this model')
        config, pack = saved['config'], Path(saved['pack_path'])
        if args.variant and args.variant != model_config(config).variant:
            parser.error('--variant differs from the frozen checkpoint')
        if args.pack and resolve(args.pack) != pack:
            parser.error('--pack differs from the checkpoint')
        engineering = bool(saved['engineering'])
        del saved
    else:
        if args.pack is None:
            parser.error('--pack is required for a new run')
        config = json.loads(resolve(args.config or 'config/training_diffusion.json').read_text(encoding='utf-8-sig'))
        if args.variant:
            config['variant'] = args.variant
            config['model']['variant'] = args.variant
        if args.steps is not None:
            config['steps'] = args.steps
        pack, engineering = args.pack, args.engineering
    result = run(config, pack, args.task, output=args.output, resume=args.resume,
                 engineering=engineering, full_verify=args.full_verify,
                 stop_after=args.stop_after, check_only=args.check_only)
    if isinstance(result, Path):
        print('Output: ' + str(result), flush=True)


if __name__ == '__main__':
    main()
