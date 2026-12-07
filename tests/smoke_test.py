"""
End-to-end smoke test for the RETFound Plus fine-tuning code. Runs on CPU in a few minutes.

  python tests/smoke_test.py                                  # all checks with synthetic data
  python tests/smoke_test.py --weights /path/retfound_plus.pth  # also load the real pre-trained weights

Checks
  1. environment (package versions)
  2. C-index / integrated Brier score against a brute-force reference
  3. RETFound Plus (ViT-L/16) builds and runs a forward pass, output = (mu, log_sigma)
  4. pre-trained checkpoint loading: key prefixes are handled, a mismatching checkpoint fails loudly
  5. main_finetune.py end to end on synthetic data (small ViT, CPU): train -> resume -> --eval
  6. a training set smaller than one batch stops with a clear error
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RESULTS = []


def check(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            print('\n=== %s ===' % name, flush=True)
            try:
                fn(*a, **k)
                RESULTS.append((name, 'PASS', '%.1fs' % (time.time() - t0)))
            except Exception as e:  # report and continue with the other checks
                traceback.print_exc()
                RESULTS.append((name, 'FAIL', '%s: %s' % (type(e).__name__, e)))
        return run
    return deco


@check('1. environment')
def check_environment():
    import platform
    import numpy, pandas, PIL, sklearn, scipy, timm, torch, torchvision, lifelines
    print('python      ', platform.python_version(), platform.platform())
    for m in [torch, torchvision, timm, numpy, pandas, PIL, sklearn, scipy, lifelines]:
        print('%-12s %s' % (m.__name__, m.__version__))
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401
    print('CUDA available:', torch.cuda.is_available())


@check('2. C-index / IBS against brute force')
def check_metrics():
    import numpy as np
    from lifelines import KaplanMeierFitter
    from util.utils import concordance_index, integrated_brier_score, logistic_survival_fn_gen

    rng = np.random.RandomState(0)
    n = 300
    mu = 2.0 + 0.3 * rng.randn(n)
    T = np.exp(mu + 0.4 * rng.logistic(size=n))
    C = rng.uniform(1, 15, n)
    t = np.minimum(T, C)
    e = (T <= C).astype(float)
    tau = 5.0

    G = KaplanMeierFitter().fit(t, 1 - e).survival_function_at_times(t).values
    num = den = 0.
    for i in range(n):
        if e[i] == 1 and t[i] < tau and G[i] > 0:
            w = 1. / G[i] ** 2
            for j in range(n):
                if t[j] > t[i]:
                    den += w
                    num += w * (1. if mu[i] < mu[j] else 0.5 if mu[i] == mu[j] else 0.)
    c = concordance_index(tau, t, mu, e)
    print('C-index: code %.6f  brute force %.6f' % (c, num / den))
    assert abs(c - num / den) < 1e-10

    assert concordance_index(np.inf, T, np.log(T), np.ones(n)) == 1.0
    assert concordance_index(np.inf, T, -np.log(T), np.ones(n)) == 0.0
    assert concordance_index(np.inf, T, np.zeros(n), np.ones(n)) == 0.5

    good = integrated_brier_score(logistic_survival_fn_gen(mu, np.full(n, .4)), t, e, t_max=tau)
    bad = integrated_brier_score(logistic_survival_fn_gen(-mu, np.full(n, .4)), t, e, t_max=tau)
    print('IBS: informative model %.4f  reversed model %.4f' % (good, bad))
    assert 0 <= good < bad


@check('3. RETFound Plus (ViT-L/16) forward pass')
def check_retfound_plus(weights=None):
    import torch
    from models import vision_transformer as models_vit
    from util.utils import loglogistic_activation, logistic_nll_loss

    model = models_vit.retfound_plus(img_size=224, num_classes=2, drop_path_rate=0.2)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print('parameters: %.1f M' % n_params)
    assert 300 < n_params < 310, 'unexpected size for ViT-L/16'

    if weights:
        from main_finetune import load_pretrained_weights
        load_pretrained_weights(model, weights)
        print('real pre-trained weights loaded without missing backbone keys')

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 2), out.shape
    mu, log_sigma = loglogistic_activation(out)
    loss = logistic_nll_loss(mu, log_sigma, torch.tensor([1.5, 4.0]), torch.tensor([1, 0]))
    print('output', tuple(out.shape), 'mu', mu.tolist(), 'loss %.4f' % loss.item())
    assert torch.isfinite(loss)


@check('4. pre-trained checkpoint loading')
def check_checkpoint_loading(tmp):
    import torch
    from models import vision_transformer as models_vit
    from main_finetune import load_pretrained_weights

    src = models_vit.vit_tiny_patch16_224(num_classes=0)
    # iBOT / DDP style: weights under 'student' with 'module.backbone.' prefix and a projection head
    sd = {'module.backbone.' + k: v for k, v in src.state_dict().items()}
    sd['module.head.mlp.0.weight'] = torch.zeros(8, 192)
    path = os.path.join(tmp, 'fake_pretrained.pth')
    torch.save({'student': sd, 'epoch': 199}, path)

    model = models_vit.vit_tiny_patch16_224(num_classes=2)
    load_pretrained_weights(model, path)
    assert torch.equal(model.blocks[0].attn.qkv.weight, src.blocks[0].attn.qkv.weight), 'weights not loaded'
    print('prefixed checkpoint loaded correctly')

    bad = {k: v for k, v in src.state_dict().items() if not k.startswith('blocks.3.')}
    bad_path = os.path.join(tmp, 'bad_pretrained.pth')
    torch.save({'model': bad}, bad_path)
    try:
        load_pretrained_weights(models_vit.vit_tiny_patch16_224(num_classes=2), bad_path)
    except RuntimeError as e:
        print('mismatching checkpoint rejected as expected:', str(e)[:80], '...')
    else:
        raise AssertionError('a checkpoint with missing backbone keys was accepted silently')


def make_synthetic_data(root):
    import numpy as np
    import pandas as pd
    from PIL import Image

    rng = np.random.RandomState(0)
    img_dir = os.path.join(root, 'images')
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for i in range(20):
        name = 'img_%02d.jpg' % i
        Image.fromarray(rng.randint(0, 255, (256, 256, 3), dtype=np.uint8)).save(os.path.join(img_dir, name))
        rows.append({'image': name, 'tte': round(float(rng.uniform(0.3, 9.0)), 2), 'event': int(rng.rand() < 0.5)})
    train = pd.DataFrame(rows[:12])
    # rows that must be skipped with a warning: tte = 0 and a missing image
    train = pd.concat([train, pd.DataFrame([{'image': 'img_00.jpg', 'tte': 0.0, 'event': 1},
                                            {'image': 'missing.jpg', 'tte': 2.0, 'event': 0}])])
    val = pd.DataFrame(rows[12:])
    val.loc[val.index[:3], 'event'] = 1  # make sure there are events before 5 years
    val.loc[val.index[:3], 'tte'] = [0.8, 1.5, 2.5]
    train.to_csv(os.path.join(root, 'train.csv'), index=False)
    val.rename(columns={'image': 'images'}).to_csv(os.path.join(root, 'val.csv'), index=False)  # old column name


def run_main(extra, tmp, expect_failure=False):
    cmd = [sys.executable, os.path.join(ROOT, 'main_finetune.py'),
           '--model', 'vit_tiny_patch16_224', '--device', 'cpu',
           '--batch_size', '4', '--num_workers', '0', '--no_pin_mem',
           '--data_path', os.path.join(tmp, 'data'),
           '--output_dir', os.path.join(tmp, 'out'), '--log_dir', os.path.join(tmp, 'out', 'log'),
           '--task', 'smoke', '--eval_times', '5', '10'] + extra
    print('$', ' '.join(cmd), flush=True)
    env = dict(os.environ)
    for k in ['RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'SLURM_PROCID']:
        env.pop(k, None)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    tail = '\n'.join(proc.stdout.splitlines()[-25:])
    print(tail)
    if expect_failure:
        if proc.returncode == 0:
            raise AssertionError('main_finetune.py was expected to stop with an error but exited normally')
    elif proc.returncode != 0:
        raise RuntimeError('main_finetune.py exited with code %d' % proc.returncode)
    return proc.stdout


@check('5. main_finetune.py end to end (train -> resume -> eval)')
def check_end_to_end(tmp):
    data = os.path.join(tmp, 'data')
    make_synthetic_data(data)
    task_dir = os.path.join(tmp, 'out', 'smoke')

    out = run_main(['--epochs', '2', '--warmup_epochs', '1', '--blr', '2e-4',
                    '--finetune', os.path.join(tmp, 'fake_pretrained.pth')], tmp)
    assert 'lr: 2.00e-04 (not scaled by batch size)' in out, 'learning rate is scaled'
    assert 'skipped 1 rows with invalid labels' in out and 'skipped 1 invalid/missing images' in out
    assert 'at tau = 5 years' in out and 'at tau = 10 years' in out
    for f in ['checkpoint-best.pth', 'checkpoint-latest.pth', 'log.txt']:
        assert os.path.isfile(os.path.join(task_dir, f)), 'missing ' + f
    with open(os.path.join(task_dir, 'log.txt')) as f:
        logs = [json.loads(line) for line in f]
    assert len(logs) == 2 and 'val_c-index@5' in logs[-1] and 'val_ibs@10' in logs[-1]
    import math
    assert math.isfinite(logs[-1]['val_loss']) and logs[-1]['val_loss'] != 0, 'validation loss is not computed'
    print('epoch logs:', [{k: round(v, 4) for k, v in l.items() if k.startswith('val_c') or k == 'val_loss'}
                          for l in logs])

    out = run_main(['--epochs', '3', '--warmup_epochs', '1',
                    '--resume', os.path.join(task_dir, 'checkpoint-latest.pth')], tmp)
    assert 'Continue from epoch 2' in out, 'resume did not restore the training state'

    run_main(['--eval', '--resume', os.path.join(task_dir, 'checkpoint-best.pth')], tmp)
    with open(os.path.join(task_dir, 'eval_results.json')) as f:
        res = json.load(f)
    print('eval_results.json:', res)
    assert 'c-index@5' in res and 'ibs@10' in res


@check('6. training set smaller than one batch gives a clear error')
def check_tiny_train_set(tmp):
    # uses the synthetic data of check 5: 12 valid training samples
    assert os.path.isfile(os.path.join(tmp, 'data', 'train.csv')), 'synthetic data missing (check 5 failed?)'
    out = run_main(['--epochs', '1', '--batch_size', '16', '--task', 'smoke_tiny'], tmp, expect_failure=True)
    assert 'fewer than --batch_size 16' in out, 'the error message does not explain the cause'
    assert 'ZeroDivisionError' not in out
    print('stopped with a clear error as expected')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default='', help='optional path to the real RETFound Plus weights')
    parser.add_argument('--keep', action='store_true', help='keep the temporary folder')
    args = parser.parse_args()

    tmp = tempfile.mkdtemp(prefix='rfp_smoke_')
    try:
        check_environment()
        check_metrics()
        check_retfound_plus(args.weights or None)
        check_checkpoint_loading(tmp)
        check_end_to_end(tmp)
        check_tiny_train_set(tmp)
    finally:
        if args.keep:
            print('\ntemporary files kept in', tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    print('\n' + '=' * 70)
    for name, status, info in RESULTS:
        print('%-4s  %-55s %s' % (status, name, info))
    n_fail = sum(s == 'FAIL' for _, s, _ in RESULTS)
    print('=' * 70)
    print('ALL CHECKS PASSED' if n_fail == 0 else '%d CHECK(S) FAILED' % n_fail)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
