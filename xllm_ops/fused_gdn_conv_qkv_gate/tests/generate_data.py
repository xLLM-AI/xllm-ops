#!/usr/bin/env python3
"""Generate Ascend 910_93 inputs for FusedGdnConvQkvGate: 66 accuracy cases and 16 fixed performance cases."""
# Standalone input generation requires Python 3.10+, PyTorch and NumPy.
# Accuracy: --suite all; performance: --suite perf; options: --help.
# Reference outputs are prepared separately according to the taskbook.
from __future__ import annotations
import argparse
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_NAMES = (
    'qkv', 'conv_weight', 'conv_cache', 'cu_seqlens',
    'conv_read_indices', 'conv_write_indices', 'initial_state',
    'a', 'b', 'a_log', 'dt_bias',
)
OP = 'FusedGdnConvQkvGate'


def make_cfg(seq_lens, key_dim, value_dim, num_value_heads, kernel_size=4,
             cache_hist=None, cache_stride=None, cache_col_offset=0,
             initial_state=None, dtype='bfloat16', num_cache_slots=None,
             slot_mode='disjoint', compute_gate=True, seed=None):
    conv_dim = 2 * key_dim + value_dim
    num_seqs = len(seq_lens)
    if cache_hist is None:
        cache_hist = max(1, kernel_size - 1)
    if cache_stride is None:
        cache_stride = cache_col_offset + conv_dim
    if initial_state is None:
        initial_state = [False] * num_seqs
    if num_cache_slots is None:
        num_cache_slots = max(32, num_seqs * 2)
    cfg = dict(
        seq_lens=list(seq_lens),
        key_dim=key_dim,
        value_dim=value_dim,
        num_value_heads=num_value_heads,
        kernel_size=kernel_size,
        cache_hist=cache_hist,
        cache_stride=cache_stride,
        cache_col_offset=cache_col_offset,
        initial_state=list(initial_state),
        dtype=dtype,
        num_cache_slots=num_cache_slots,
        slot_mode=slot_mode,
        compute_gate=compute_gate,
    )
    if seed is not None:
        cfg['seed'] = seed
    return cfg


def fixed_cases():
    return {
        'dec_b1_d4096':          make_cfg([1],                  1024, 2048, 16, 4, 3,  4096,    0, [True],                   'bfloat16'),
        'dec_b4_d4096':          make_cfg([1] * 4,              1024, 2048, 16, 4, 3,  4096,    0, [True] * 4,               'bfloat16'),
        'dec_b8_d4096':          make_cfg([1] * 8,              1024, 2048, 16, 4, 3,  4096,    0, [True] * 8,               'bfloat16'),
        'dec_b16_d4096':         make_cfg([1] * 16,             1024, 2048, 16, 4, 3,  4096,    0, [True] * 16,              'bfloat16'),
        'mtp_b4_w4_d4096':       make_cfg([4] * 4,              1024, 2048, 16, 4, 3,  4096,    0, [True] * 4,               'bfloat16'),
        'mtp_b16_w4_d4096':      make_cfg([4] * 16,             1024, 2048, 16, 4, 3,  4096,    0, [True] * 16,              'bfloat16'),
        'prefill_b1_t256':       make_cfg([256],                1024, 2048, 16, 4, 3,  4096,    0, [False],                  'bfloat16'),
        'prefill_b1_t1024':      make_cfg([1024],               1024, 2048, 16, 4, 3,  4096,    0, [False],                  'bfloat16'),
        'prefill_b1_t1024_cont': make_cfg([1024],               1024, 2048, 16, 4, 3,  4096,    0, [True],                   'bfloat16'),
        'prefill_b1_t2048':      make_cfg([2048],               1024, 2048, 16, 4, 3,  4096,    0, [False],                  'bfloat16'),
        'prefill_b1_t4096':      make_cfg([4096],               1024, 2048, 16, 4, 3,  4096,    0, [False],                  'bfloat16'),
        'varlen_b4_mixed':       make_cfg([1, 3, 512, 1024],    1024, 2048, 16, 4, 3,  4096,    0, [True, True, False, True],'bfloat16'),
        'varlen_b8_t2048':       make_cfg([64, 128, 256, 512, 128, 256, 384, 320],
                                          1024, 2048, 16, 4, 3, 4096, 0, [False, True] * 4, 'bfloat16'),
        'tp1_d8192_t1024':       make_cfg([1024],               2048, 4096, 32, 4, 3,  8192,    0, [False],                  'bfloat16'),
        'stride_offset_t1024':   make_cfg([1024],               1024, 2048, 16, 4, 3, 16388, 4096, [True],                   'bfloat16'),
        'fp16_b1_t1024':         make_cfg([1024],               1024, 2048, 16, 4, 3,  4096,    0, [False],                  'float16'),
    }


def random_cases(seed=42):
    rng = random.Random(seed)
    cases = {}
    dim_profiles = (
        (256, 512, 8),
        (512, 1024, 16),
        (1024, 2048, 16),
        (1024, 2048, 32),
    )
    for i in range(38):
        num_seqs = rng.choice((1, 2, 4, 6, 8))
        kd, vd, hv = rng.choice(dim_profiles)
        conv_dim = 2 * kd + vd
        k = rng.choices((2, 3, 4), weights=(0.15, 0.25, 0.60))[0]
        hist_extra = 1 if (i % 6 == 0) else 0
        cache_hist = (k - 1) + hist_extra
        r = rng.random()
        if r < 0.30:
            seq_lens = [rng.choice((1, 2, 3, 4)) for _ in range(num_seqs)]
        elif r < 0.65:
            seq_lens = [rng.randint(8, 128) for _ in range(num_seqs)]
        else:
            seq_lens = [rng.choice((1, 3, 17, 64, 192, 384, 512)) for _ in range(num_seqs)]
        # Keep total tokens bounded for compact binary test files
        if sum(seq_lens) > 1536:
            seq_lens = [max(1, l // 2) for l in seq_lens]
        init_state = [rng.choice((True, False)) for _ in range(num_seqs)]
        dtype = rng.choices(('bfloat16', 'float16', 'float32'), weights=(0.65, 0.25, 0.10))[0]
        slot_mode = rng.choice(('disjoint', 'inplace', 'mixed_neg'))
        if i % 4 == 0:
            col_off = rng.choice((128, 512, 1024))
            stride = col_off + conv_dim + rng.choice((0, 256))
        else:
            col_off = 0
            stride = conv_dim
        num_slots = max(16, num_seqs * 2 + 4)
        cases[f'random_{i:02d}'] = make_cfg(
            seq_lens, kd, vd, hv, kernel_size=k,
            cache_hist=cache_hist, cache_stride=stride, cache_col_offset=col_off,
            initial_state=init_state, dtype=dtype,
            num_cache_slots=num_slots, slot_mode=slot_mode,
        )
    return cases


def combination_cases():
    # Cover kernel_size in {2, 3, 4, 5} x dtype in {bfloat16, float16, float32} (12 combinations)
    profiles = (
        ('inplace_short',  [1, 2, 5, 19],   256,  512,  8, 0,   0, 0,   [True, True, False, True], 'inplace'),
        ('histpad_offset', [3, 64, 129],    512, 1024, 16, 1, 256, 512, [True, False, True],       'disjoint'),
        ('unaligned_neg',  [1, 7, 33, 257], 192,  384, 12, 0, 128, 128, [False, True, True, False],'mixed_neg'),
        ('long_single',    [768],           512, 1024, 16, 1,   0, 0,   [True],                    'inplace'),
    )
    cases = {}
    idx = 0
    for k, dt in itertools.product((2, 3, 4, 5), ('bfloat16', 'float16', 'float32')):
        pname, lens, kd, vd, hv, h_extra, col_off, extra_stride, ini, smode = profiles[idx % len(profiles)]
        conv_dim = 2 * kd + vd
        stride = col_off + conv_dim + extra_stride
        cases[f'k{k}_{dt}_{pname}_s7'] = make_cfg(
            lens, kd, vd, hv, kernel_size=k,
            cache_hist=(k - 1) + h_extra,
            cache_stride=stride,
            cache_col_offset=col_off,
            initial_state=ini,
            dtype=dt,
            num_cache_slots=max(16, len(lens) * 2 + 4),
            slot_mode=smode,
            seed=7,
        )
        idx += 1
    return cases


def case_catalog(shape_seed=42):
    return {**fixed_cases(), **random_cases(shape_seed), **combination_cases()}


def _torch_dtype(name):
    return {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[name]


def prepare_case(config, seed=7):
    gen = torch.Generator().manual_seed(seed)
    lens = config['seq_lens']
    kd = config['key_dim']
    vd = config['value_dim']
    hv = config['num_value_heads']
    k = config['kernel_size']
    cache_hist = config['cache_hist']
    stride = config['cache_stride']
    num_slots = config['num_cache_slots']
    conv_dim = 2 * kd + vd
    num_tokens = sum(lens)
    num_seqs = len(lens)
    dt = _torch_dtype(config['dtype'])

    qkv = (torch.randn(num_tokens, conv_dim, generator=gen) * 0.5).to(dt)
    conv_weight = (torch.randn(k, conv_dim, generator=gen) * 0.5).to(dt)
    conv_cache = (torch.randn(num_slots, cache_hist, stride, generator=gen) * 0.5).to(dt)

    cu = [0]
    for l in lens:
        cu.append(cu[-1] + l)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)

    slot_mode = config['slot_mode']
    if slot_mode == 'inplace':
        ridx = torch.arange(num_seqs, dtype=torch.int32)
        widx = torch.arange(num_seqs, dtype=torch.int32)
    elif slot_mode == 'cross':
        # Read slots 0..N-1, write slots 1..N: adjacent sequence read/write overlap.
        ridx = torch.arange(num_seqs, dtype=torch.int32)
        widx = torch.arange(1, num_seqs + 1, dtype=torch.int32)
    elif slot_mode == 'mixed_neg':
        ridx = torch.arange(num_seqs, dtype=torch.int32)
        widx = torch.arange(num_seqs, 2 * num_seqs, dtype=torch.int32)
        if num_seqs >= 2:
            widx[-1] = -1  # skip cache write for last sequence
        if num_seqs >= 3:
            ridx[0] = -1   # negative read slot treated as zero history
    else:
        ridx = torch.arange(num_seqs, dtype=torch.int32)
        widx = torch.arange(num_seqs, 2 * num_seqs, dtype=torch.int32)

    initial_state = torch.tensor(config['initial_state'], dtype=torch.bool)
    a = (torch.randn(num_tokens, hv, generator=gen) * 0.5).to(dt)
    b = (torch.randn(num_tokens, hv, generator=gen) * 0.5).to(dt)
    a_log = (torch.randn(hv, generator=gen) * 0.5).to(torch.float32)
    dt_bias = (torch.randn(hv, generator=gen) * 0.5).to(torch.float32)

    return (
        qkv, conv_weight, conv_cache, cu_seqlens,
        ridx, widx, initial_state, a, b, a_log, dt_bias,
    )


def descriptors(name, config, base=ROOT, data_dir=None):
    lens = config['seq_lens']
    kd = config['key_dim']
    vd = config['value_dim']
    hv = config['num_value_heads']
    k = config['kernel_size']
    cache_hist = config['cache_hist']
    stride = config['cache_stride']
    num_slots = config['num_cache_slots']
    conv_dim = 2 * kd + vd
    num_tokens = sum(lens)
    num_seqs = len(lens)
    dt = config['dtype']

    shapes = [
        [num_tokens, conv_dim],
        [k, conv_dim],
        [num_slots, cache_hist, stride],
        [num_seqs + 1],
        [num_seqs],
        [num_seqs],
        [num_seqs],
        [num_tokens, hv],
        [num_tokens, hv],
        [hv],
        [hv],
    ]
    dtypes = [dt, dt, dt, 'int32', 'int32', 'int32', 'bool', dt, dt, 'float32', 'float32']
    inputs = []
    for field, shape, fdt in zip(INPUT_NAMES, shapes, dtypes):
        path = Path('generated_data/v1') / name / (field + '.bin') if data_dir is None else data_dir / name / (field + '.bin')
        if path.is_absolute():
            try:
                path = path.relative_to(base)
            except ValueError:
                pass
        if fdt in ('bfloat16', 'float16', 'float32'):
            vrange = [-4, 4]
        elif field == 'cu_seqlens':
            vrange = [0, num_tokens]
        elif fdt == 'int32':
            vrange = [-1, num_slots - 1]
        else:
            vrange = [0, 1]
        inputs.append(dict(
            name=field, format='ND', data_type=fdt, param_type='required',
            shape=shape, data_path=str(path), value_range=vrange,
        ))

    out_tol = 0.1 if dt == 'bfloat16' else (0.05 if dt == 'float16' else 0.01)
    outputs = [
        dict(name='q_out', format='ND', data_type=dt, param_type='required',
             shape=[num_tokens, kd], data_path='', golden_path='', err_threshold=[out_tol, 0]),
        dict(name='k_out', format='ND', data_type=dt, param_type='required',
             shape=[num_tokens, kd], data_path='', golden_path='', err_threshold=[out_tol, 0]),
        dict(name='v_out', format='ND', data_type=dt, param_type='required',
             shape=[num_tokens, vd], data_path='', golden_path='', err_threshold=[out_tol, 0]),
        dict(name='g_out', format='ND', data_type=dt, param_type='required',
             shape=[num_tokens, hv], data_path='', golden_path='', err_threshold=[out_tol, 0]),
        dict(name='beta_out', format='ND', data_type=dt, param_type='required',
             shape=[num_tokens, hv], data_path='', golden_path='', err_threshold=[out_tol, 0]),
        dict(name='conv_cache_out', format='ND', data_type=dt, param_type='required',
             shape=[num_slots, cache_hist, stride], data_path='', golden_path='', err_threshold=[out_tol, 0]),
    ]
    case = dict(
        case_name=name,
        op_name=OP,
        case_path=str(base),
        input_desc=inputs,
        output_desc=outputs,
        attr_desc=[
            dict(name='key_dim', type='int', value=kd),
            dict(name='value_dim', type='int', value=vd),
            dict(name='compute_gate', type='bool', value=bool(config['compute_gate'])),
            dict(name='cache_col_offset', type='int', value=int(config['cache_col_offset'])),
        ],
    )
    if (base / 'golden.py').is_file():
        case['expect_func'] = str(base / 'golden.py') + ':calc_expect_func'
    return case


def check_generated(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    fixed, sampled = fixed_cases(), random_cases(manifest.get('shape_seed', 42))
    combined = combination_cases()
    catalog = {**fixed, **sampled, **combined}
    suites = {'fixed': list(fixed), 'random': list(sampled),
              'combinations': list(combined), 'perf': list(fixed), 'all': list(catalog)}
    names = [case['case_name'] for case in manifest['cases']]
    if manifest.get('suite') not in (*suites, 'custom'):
        raise ValueError('Unknown suite in input manifest')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate case names in input manifest')
    if manifest.get('suite') in suites and names != suites[manifest['suite']]:
        raise ValueError('Generated case selection disagrees with the declared suite')
    if manifest.get('case_count', len(names)) != len(names):
        raise ValueError('Generated case count disagrees with the input manifest')
    expected_perf = [name for name in names if name in fixed]
    if manifest.get('performance_case_names', expected_perf) != expected_perf:
        raise ValueError('Performance cases must come from the fixed 16 only')
    cases = json.loads((directory / 'case.generated.json').read_text())
    if [c['case_name'] for c in cases] != [c['case_name'] for c in manifest['cases']]:
        raise ValueError('Generated cases do not match the input manifest')
    for case in manifest['cases']:
        if case['case_name'] not in catalog or case['config'] != catalog[case['case_name']]:
            raise ValueError('Generated case configuration is stale: ' + case['case_name'])
        expected_seed = catalog[case['case_name']].get('seed', manifest['master_seed'])
        if case.get('seed', manifest['master_seed']) != expected_seed:
            raise ValueError('Generated case seed disagrees with its configuration')
        generated = next(c for c in cases if c['case_name'] == case['case_name'])
        for item in case['inputs'].values():
            path = Path(item['path'])
            if not path.is_absolute():
                path = ROOT / path
            if path.stat().st_size != item['bytes']:
                raise ValueError('Input integrity mismatch: ' + str(path))
        for desc in generated['input_desc']:
            item = case['inputs'][desc['name']]
            if desc['shape'] != item['shape'] or desc['data_type'] != item['dtype']:
                raise ValueError('Generated descriptor disagrees with input manifest')
            if (Path(generated['case_path']) / desc['data_path']).resolve() != (ROOT / item['path']).resolve():
                raise ValueError('Generated case uses a different input file')
    print(json.dumps({'verified_cases': len(manifest['cases']),
                      'input_files': sum(len(x['inputs']) for x in manifest['cases'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--all', action='store_true',
                        help='Alias for --suite fixed (16 cases); use --suite all for all 66 accuracy cases')
    parser.add_argument('--suite', choices=('fixed', 'random', 'combinations', 'perf', 'all'), default='fixed',
                        help='fixed=16; random=38; combinations=12; perf=16 fixed; all=66 accuracy')
    parser.add_argument('--shape-seed', type=int, default=42)
    parser.add_argument('--master-seed', type=int, default=7,
                        help='Data seed for fixed/random cases; combinations use their configured seeds')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'generated_data/v1')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--check', action='store_true', help='Verify generated input sizes and descriptors')
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    if args.check:
        return check_generated(directory)
    if args.all and (args.suite != 'fixed' or args.case):
        parser.error('--all selects the fixed 16; use --suite all for 66 accuracy cases')
    fixed, sampled = fixed_cases(), random_cases(args.shape_seed)
    combined = combination_cases()
    catalog = {**fixed, **sampled, **combined}
    suites = {'fixed': list(fixed), 'random': list(sampled),
              'combinations': list(combined), 'perf': list(fixed), 'all': list(catalog)}
    names = args.case or suites[args.suite]
    if len(set(names)) != len(names) or set(names) - set(catalog):
        parser.error('Use unique known case names')
    if not args.overwrite:
        collisions = [directory / name / (field + '.bin')
                      for name in names for field in INPUT_NAMES
                      if (directory / name / (field + '.bin')).exists()]
        if collisions:
            raise FileExistsError(str(collisions[0]) + ' exists; use --overwrite explicitly')
    global torch
    import torch
    import numpy as np
    torch.set_num_threads(8)
    directory.mkdir(parents=True, exist_ok=True)
    cases = []
    manifest = {
        'operator': OP,
        'target': 'Ascend910_93',
        'format_version': 3,
        'master_seed': args.master_seed,
        'shape_seed': args.shape_seed,
        'suite': 'custom' if args.case else args.suite,
        'case_count': len(names),
        'performance_case_names': [name for name in names if name in fixed],
        'rng': 'torch.Generator CPU, restarted per case with its recorded seed',
        'torch_version': torch.__version__,
        'numpy_version': np.__version__,
        'cases': [],
    }
    for name in names:
        config = catalog[name]
        seed = config.get('seed', args.master_seed)
        data = prepare_case(config, seed=seed)
        case = descriptors(name, config, data_dir=directory)
        items = {}
        (directory / name).mkdir(exist_ok=True)
        for desc, tensor in zip(case['input_desc'], data):
            assert list(tensor.shape) == desc['shape']
            path = directory / name / (desc['name'] + '.bin')
            tensor = tensor.contiguous()
            desc['value_range'] = [float(tensor.float().min()), float(tensor.float().max())]
            if tensor.dtype == torch.bfloat16:
                tensor.view(torch.uint16).numpy().tofile(path)
            else:
                tensor.numpy().tofile(path)
            relative = path
            try:
                relative = path.relative_to(ROOT)
            except ValueError:
                pass
            items[desc['name']] = {
                'path': str(relative),
                'shape': desc['shape'],
                'dtype': desc['data_type'],
                'bytes': path.stat().st_size,
            }
        cases.append(case)
        manifest['cases'].append({'case_name': name, 'config': config, 'seed': seed, 'inputs': items})
        print('generated ' + name, flush=True)
    for name, value in [('case.generated.json', cases), ('manifest.json', manifest)]:
        (directory / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    print('case file: ' + str(directory / 'case.generated.json'))


if __name__ == '__main__':
    main()
