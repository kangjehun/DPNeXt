import os
import sys

from utils.utils import print_colored

class AverageMeter():
    """ Computes and stores the average and current value """
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def display_result(result_dict):
    ordered_keys = []
    ordered_keys.append('mIoU')
    depth_keys = ['d1', 'd2', 'd3', 'abs_rel', 'rmse', 'sq_rel', 'rmse_log', 'log10', 'silog']
    for k in depth_keys:
        if k in result_dict: ordered_keys.append(k)
    for k in result_dict.keys():
        if k not in ordered_keys:
            ordered_keys.append(k)
    # Get string values
    val_strs = {k: f'{result_dict[k]:.4f}' for k in ordered_keys}
    # Calculate dynamic width
    padding = 4
    col_widths = {k: max(len(k), len(val_strs[k])) + padding for k in ordered_keys}
    total_width = sum(col_widths.values())
    # Construct String
    line = "\n"
    line += "=" * total_width + '\n'
    # Headers
    for k in ordered_keys:
        line += "{:^{}}".format(k, col_widths[k])
    line += "\n"
    # Values
    for k in ordered_keys:
        line += "{:^{}}".format(val_strs[k], col_widths[k])
    line += "\n"
    line += "=" * total_width + '\n'
    return line

def log_args_to_txt(log_txt, args):
    if not os.path.exists(log_txt):
        with open(log_txt, 'w') as txtfile:
            args_ = vars(args)
            args_str = ''
            for k, v in args_.items():
                args_str = args_str + str(k) + ':' + str(v) + ',\t\n'
            txtfile.write(args_str + '\n')
    else:
        print_colored(f'Log file {log_txt} already exists', 'bright_red')
        sys.exit()
        
def log_model_summary(filepath, model, name='Model'):
    """ Logs model layers grouped by Trainable/Frozen status to a text file """
    with open(filepath, 'a') as f:
        # Header
        f.write(f'\n{"="*100}\n')
        f.write(f' {name.upper()} SUMMARY \n')
        f.write(f'{"="*100}\n')
        # Column Headers
        header = f'{"Layer Name":<60} {"Shape":<30} {"Param #"}\n'
        f.write(header)
        f.write(f'{"-"*100}\n')
        total_params = 0
        trainable_params = 0
        frozen_params = 0
        # Trainable Parameters
        f.write(f' [ TRAINABLE PARAMETERS ]\n')
        f.write(f'{"-"*100}\n')
        for n, p in model.named_parameters():
            if p.requires_grad:
                shape = str(list(p.shape))
                count = p.numel()
                trainable_params += count
                total_params += count
                line = f'{n:<60} {shape:<30} {count:,}\n'
                f.write(line)
        f.write(f'{"-"*100}\n')
        # Frozen Parameters
        f.write(f' [ FROZEN PARAMETERS ]\n')
        f.write(f'{"-"*100}\n')
        for n, p in model.named_parameters():
            if not p.requires_grad:
                shape = str(list(p.shape))
                count = p.numel()
                frozen_params += count
                total_params += count
                line = f'{n:<60} {shape:<30} {count:,}\n'
                f.write(line)
        # Footer / Totals
        f.write(f'{"-"*100}\n')
        f.write(f' Total Params    : {total_params:,}\n')
        f.write(f' Trainable Params: {trainable_params:,}\n')
        f.write(f' Frozen Params   : {frozen_params:,}\n')
        f.write(f'{"="*100}\n\n')