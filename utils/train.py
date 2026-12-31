import torch

import torch.nn.functional as F

from utils.utils import print_colored

try:
    # PyTorch >= 2.2
    from torch.nn.attention import SDPBackend, sdpa_kernel
    HAS_NEW_SDPA = True
except ImportError:
    # PyTorch < 2.2 (2.0.x, 2.1.x)
    from torch.backends.cuda import sdp_kernel
    HAS_NEW_SDPA = False

def check_system_capabilities(accelerator):
    """ Checks PyTorch version and verifies if High-Performance Attention is available """
    if not accelerator.is_main_process:
        return
    print_colored(f'✓ PyTorch Version: {torch.__version__}', 'bright_yellow')
    print_colored(
        f'✓ Device: {torch.cuda.get_device_name(0)} (Capability: {torch.cuda.get_device_capability(0)})',
        'bright_yellow'
    )
    # Check for High-Performance Attention
    if torch.cuda.is_available():
        device = accelerator.device
        # Create dummy tensors
        dtype = torch.float16 
        q = torch.randn(1, 8, 256, 64, device=device, dtype=dtype)
        k = torch.randn(1, 8, 256, 64, device=device, dtype=dtype)
        v = torch.randn(1, 8, 256, 64, device=device, dtype=dtype)
        if HAS_NEW_SDPA:
            # Try Flash Attention
            try:
                with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                    F.scaled_dot_product_attention(q, k, v)
                print_colored("✓ Flash Attention: AVAILABLE", "bright_yellow")
                return
            except RuntimeError:
                print("✗ Flash Attention: UNAVAILABLE")   
            # Try Memory Efficient Attention
            try:
                with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
                    F.scaled_dot_product_attention(q, k, v)
                print_colored("✓ Memory Efficient Attention: AVAILABLE", "bright_yellow")
                return
            except RuntimeError:
                print("✗ Memory Efficient Attention: UNAVAILABLE")
        else:
            # Try Flash Attention
            try:
                with sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
                    F.scaled_dot_product_attention(q, k, v)
                print_colored("✓ Flash Attention: AVAILABLE", "bright_yellow")
                return
            except RuntimeError:
                print("✗ Flash Attention: UNAVAILABLE")
            # Try Memory Efficient Attention
            try:
                with sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True):
                    F.scaled_dot_product_attention(q, k, v)
                print_colored("✓ Memory Efficient Attention: AVAILABLE", "bright_yellow")
                return
            except RuntimeError:
                print("✗ Memory Efficient Attention: UNAVAILABLE")

def load_checkpoint(accelerator, ckpt_path, model, optimizer=None, scheduler=None):
    """ Loads a checkpoint using Accelerate """
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    # Load Model Weights
    unwrapped_model = accelerator.unwrap_model(model)
    state_dict = checkpoint['model']
    new_state_dict = {}
    # Remove prefix
    for k, v in state_dict.items():
        name = k
        if name.startswith('_orig_mod.'):
            name = name[10:]
        if name.startswith('module.'):
            name = name[7:]
        new_state_dict[name] = v
    # Load weights
    missing, unexpected = unwrapped_model.load_state_dict(new_state_dict, strict=False)
    # Logging load results (only on main process)
    if accelerator.is_main_process:
        if len(missing) > 0:
            print_colored(f'[Warning] Missing keys: {missing}', 'bright_yellow')
        if len(unexpected) > 0:
            print_colored(f'[Warning] Unexpected keys: {unexpected}', 'bright_yellow')
    # Load Optimizer & Scheduler
    if optimizer is not None and 'optimizer' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer'])
        except Exception as e:
            if accelerator.is_main_process:
                print_colored(f'[Warning] Failed to load optimizer: {e}', 'bright_red')
    if scheduler is not None and 'scheduler' in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint['scheduler'])
        except Exception as e:
            if accelerator.is_main_process:
                print_colored(f'[Warning] Failed to load scheduler: {e}', 'bright_red')
    # Metadata
    start_epoch = checkpoint['epoch'] + 1
    global_step = checkpoint['global_step']
    return start_epoch, global_step