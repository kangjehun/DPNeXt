from configs.base_options import BaseOptions

from utils.utils import str2bool

class Options(BaseOptions):  
    def initialize(self):
        parser = BaseOptions.initialize(self)
        parser.add_argument('--epochs', type=int, default=200)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--base_lr', type=float, default=1e-3)
        parser.add_argument('--warmup_ratio', type=float, default=0.1)
        parser.add_argument('--model_save_freq', type=int, default=50)
        parser.add_argument('--val_freq', type=int, default=50)
        parser.add_argument('--result_save_freq', type=int, default=100)
        parser.add_argument('--log_freq', type=int, default=5)
        parser.add_argument('--checkpoint', type=str, help='the checkpoint file to test')
        parser.add_argument('--speed_resolution', type=int, nargs=2, default=[224, 224],
                            metavar=('HEIGHT', 'WIDTH'))
        parser.add_argument('--batch_size', type=int, required=True)
        parser.add_argument('--workers', type=int, default=2)
        parser.add_argument('--log_dir', type=str, default='log')
        parser.add_argument('--fusion_dim', type=int, default=256)
        parser.add_argument('--backbone', type=str, required=True, choices=[
            'dinov2_vits14_reg', 'dinov2_vitb14_reg', # DINOv2
        ])
        parser.add_argument('--out_indices', type=int, nargs='+', default=None, 
            help='Specific block indices to extract (0-based). If None, uses default')
        parser.add_argument('--freeze_backbone', type=str2bool, default='True')
        parser.add_argument('--decoder', type=str, default='dpnext', choices=['dpt', 'dpnext'])
        parser.add_argument('--intermediate_dims', nargs='+', type=int, default=[256, 512, 1024, 1024])
        parser.add_argument('--crop_size', type=int, nargs=2, required=True)
        parser.add_argument('--random_scale', type=str2bool, default='True')
        parser.add_argument('--w_seg', type=float, default=1.0)
        parser.add_argument('--w_depth', type=float, default=1.0)
        parser.add_argument('--w_boundary', type=float, default=50.0)
        parser.add_argument('--w_normal', type=float, default=10.0)
        return parser
