import torch
import torch.nn.functional as F

def time_mask(X, X_lens, mask_width, num_masks):
    """
    Apply SpecAugment-style time masking to a batch of sequences.

    Args:
        X (torch.Tensor): (B, T, C) batch of sequences (padded).
        X_lens (torch.Tensor or iterable): (B,) true lengths (<= T) for each sample.
        mask_width (int): maximum mask width (random width per mask will be sampled from [0, mask_width]).
        num_masks (int): number of separate masks to apply per sample.
    Returns:
        torch.Tensor: masked copy of X (same shape).
    """
    if mask_width <= 0 or num_masks <= 0:
        return X

    device = X.device
    B, T, C = X.shape
    X_lens = X_lens.to(device)

    masked = X.clone()
    fill_values = None  # use scalar mask_value

    for _ in range(num_masks):
        # random widths for each sample in the batch (0..mask_width)
        max_widths = (mask_width * X_lens.float()).clamp(min=1).int()
        widths = torch.randint(0, max_widths.max() + 1, (B,), device=device)
        widths = torch.minimum(widths, max_widths)   # per-sample cap


        # compute valid starts per sample: if width==0 or width >= length -> skip
        # For each sample, start in [0, X_lens[b] - widths[b]] (inclusive)
        for b in range(B):
            w = int(widths[b].item())
            true_len = int(X_lens[b].item())
            if w <= 0 or true_len <= 0:
                continue
            if w >= true_len:
                # If mask covers full valid region, start at 0 (mask all valid timesteps)
                start = 0
                end = true_len
            else:
                max_start = true_len - w
                # sample start uniformly 0..max_start
                start = int(torch.randint(0, max_start + 1, (1,), device=device).item())
                end = start + w
            masked[b, start:end, :] = float(0.0)

    return masked