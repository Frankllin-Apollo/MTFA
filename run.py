import argparse
import math

from torch.backends import cudnn

from trainer import Trainer
from utils import mkdir, set_seed


DATASET_PROFILES = {
    'SMD':          dict(channels=38, epochs=3,  ratio=0.45, lr=1e-4, temp=50.0),
    'MSL':          dict(channels=55, epochs=3,  ratio=0.80, lr=1e-4, temp=50.0),
    'SWaT':         dict(channels=51, epochs=4,  ratio=0.27, lr=1e-4, temp=50.0),
    'PSM':          dict(channels=25, epochs=10, ratio=0.70, lr=1e-4, temp=50.0),
    'HAI':          dict(channels=79, epochs=10, ratio=1.00, lr=1e-4, temp=50.0),
    'SWAN':         dict(channels=38, epochs=1,  ratio=1.00, lr=5e-5, temp=1.0),
    'NIPS_TS_Swan': dict(channels=38, epochs=1,  ratio=1.00, lr=5e-5, temp=1.0),
}


def _validate_args(args):
    if args.checkpoint_path is not None and args.mode != 'test':
        raise ValueError(
            '--checkpoint_path is only allowed with --mode test '
            '(do not pass an external checkpoint with --mode train or --mode both).'
        )
    if args.num_epochs <= 0:
        raise ValueError(f'--num_epochs must be positive, got {args.num_epochs}')
    if args.patience <= 0:
        raise ValueError(f'--patience must be positive, got {args.patience}')
    if args.batch_size <= 0:
        raise ValueError(f'--batch_size must be positive, got {args.batch_size}')
    if args.accumulation_steps <= 0:
        raise ValueError(f'--accumulation_steps must be positive, got {args.accumulation_steps}')
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise ValueError(f'--lr must be a positive finite float, got {args.lr}')

    if args.win_size <= 0:
        raise ValueError(f'--win_size must be positive, got {args.win_size}')
    if args.input_c <= 0 or args.output_c <= 0:
        raise ValueError(f'--input_c and --output_c must be positive, got {args.input_c}, {args.output_c}')

    if args.d_model <= 0 or args.d_model % 2 != 0:
        raise ValueError(f'--d_model must be a positive even integer, got {args.d_model}')
    if args.n_heads <= 0 or args.d_model % args.n_heads != 0:
        raise ValueError(
            f'--n_heads ({args.n_heads}) must be positive and divide --d_model ({args.d_model})'
        )
    if args.e_layers <= 0:
        raise ValueError(f'--e_layers must be positive, got {args.e_layers}')
    if args.d_ff <= 0:
        raise ValueError(f'--d_ff must be positive, got {args.d_ff}')
    if not math.isfinite(args.dropout) or not (0.0 <= args.dropout < 1.0):
        raise ValueError(f'--dropout must be in [0, 1), got {args.dropout}')
    if args.small_kernel <= 0 or args.large_kernel <= 0:
        raise ValueError(
            f'--small_kernel and --large_kernel must be positive, '
            f'got {args.small_kernel}, {args.large_kernel}'
        )

    n_freq = args.win_size // 2 + 1
    if args.n_bands <= 0 or args.band_size <= 0 or args.n_bands * args.band_size != n_freq:
        raise ValueError(
            f'--n_bands * --band_size ({args.n_bands}*{args.band_size}) must equal '
            f'win_size // 2 + 1 ({n_freq})'
        )
    if min(
        args.freq_d_model,
        args.freq_intra_heads,
        args.freq_inter_heads,
        args.freq_e_layers,
        args.freq_d_ff,
    ) <= 0:
        raise ValueError('All LFMA dimension and layer arguments must be positive')
    if args.freq_d_model % args.freq_intra_heads != 0 or args.freq_d_model % args.freq_inter_heads != 0:
        raise ValueError(
            f'--freq_d_model ({args.freq_d_model}) must be divisible by '
            f'--freq_intra_heads ({args.freq_intra_heads}) and --freq_inter_heads ({args.freq_inter_heads})'
        )

    if not math.isfinite(args.lambda_js) or args.lambda_js < 0.0:
        raise ValueError(f'--lambda_js must be a non-negative finite float, got {args.lambda_js}')
    if not math.isfinite(args.temp) or args.temp <= 0.0:
        raise ValueError(f'--temp must be a positive finite float, got {args.temp}')
    if not math.isfinite(args.anomaly_ratio) or not (0.0 < args.anomaly_ratio < 100.0):
        raise ValueError(f'--anomaly_ratio must be in (0, 100), got {args.anomaly_ratio}')
    if args.vus_buffer <= 0 or args.vus_thre <= 0:
        raise ValueError(
            f'--vus_buffer and --vus_thre must be positive, got {args.vus_buffer}, {args.vus_thre}'
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='MTFA: Multivariate Time Series Anomaly Detection')
    parser.add_argument('--dataset', type=str, default='SMD',
                        choices=list(DATASET_PROFILES.keys()))
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'both'])
    parser.add_argument('--data_path', type=str, default='./dataset')
    parser.add_argument('--model_save_path', type=str, default='./checkpoints')
    parser.add_argument('--checkpoint_path', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=2027)

    # Optimization & batching
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--accumulation_steps', type=int, default=16)

    # Windowing & channels
    parser.add_argument('--win_size', type=int, default=100)
    parser.add_argument('--input_c', type=int, default=None)
    parser.add_argument('--output_c', type=int, default=None)

    # MTM & Shared Encoder
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=3)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--small_kernel', type=int, default=2)
    parser.add_argument('--large_kernel', type=int, default=7)

    # LFMA
    parser.add_argument('--n_bands', type=int, default=3)
    parser.add_argument('--band_size', type=int, default=17)
    parser.add_argument('--freq_d_model', type=int, default=64)
    parser.add_argument('--freq_intra_heads', type=int, default=4)
    parser.add_argument('--freq_inter_heads', type=int, default=2)
    parser.add_argument('--freq_e_layers', type=int, default=1)
    parser.add_argument('--freq_d_ff', type=int, default=128)

    # Loss & Scoring & Evaluation
    parser.add_argument('--lambda_js', type=float, default=1.0)
    parser.add_argument('--temp', type=float, default=None)
    parser.add_argument('--anomaly_ratio', type=float, default=None)
    parser.add_argument('--vus_buffer', type=int, default=200)
    parser.add_argument('--vus_thre', type=int, default=250)
    parser.add_argument('--require_all_metrics', action='store_true')

    args = parser.parse_args(argv)
    profile = DATASET_PROFILES[args.dataset]
    if args.input_c is None:
        args.input_c = profile['channels']
    if args.output_c is None:
        args.output_c = profile['channels']
    if args.num_epochs is None:
        args.num_epochs = profile['epochs']
    if args.lr is None:
        args.lr = profile['lr']
    if args.anomaly_ratio is None:
        args.anomaly_ratio = profile['ratio']
    if args.temp is None:
        args.temp = profile['temp']

    _validate_args(args)
    return args


def main():
    args = parse_args()
    cudnn.benchmark = True
    set_seed(args.seed)
    mkdir(args.model_save_path)

    print('------------ MTFA Options -------------')
    for k, v in sorted(vars(args).items()):
        print(f'{k}: {v}')
    print('---------------------------------------')

    trainer = Trainer(vars(args))
    if args.mode in ('train', 'both'):
        trainer.train()
    if args.mode in ('test', 'both'):
        trainer.test()


if __name__ == '__main__':
    main()
