"""All mask use is confined to supervision, not inference."""
import torch
import torch.nn.functional as F

def losses(output, batch, weights, device):
    y, c = batch['label'].to(device), batch['category'].to(device)
    target, roi = batch['target'].to(device), batch['roi'].to(device)
    valid = batch['valid_b'].to(device).float()
    positive = y > 0.5
    detection = F.binary_cross_entropy_with_logits(output['error'], y)
    category = F.cross_entropy(output['category'][positive], c[positive]) if positive.any() else output['category'].sum() * 0
    # Normal examples explicitly learn an empty error map.
    pixel = F.binary_cross_entropy_with_logits(output['heatmap'], target, reduction='none')
    mask_bce = ((pixel * valid).sum(1) / valid.sum(1)).mean()
    prediction = output['heatmap'].sigmoid() * valid
    dice_each = 1 - (2 * (prediction * target).sum(1) + 1e-6) / (prediction.sum(1) + target.sum(1) + 1e-6)
    dice = dice_each[positive].mean() if positive.any() else prediction.sum() * 0
    # Pool A's attention-aligned descriptors using coordinates in B, not a copied A mask.
    roi = roi * valid
    roi = roi / roi.sum(1, keepdim=True).clamp_min(1e-6)
    za = F.normalize((output['region_a'] * roi[..., None]).sum(1), dim=-1)
    zb = F.normalize((output['region_b'] * roi[..., None]).sum(1), dim=-1)
    distance = (za - zb).square().sum(-1).clamp_min(1e-8).sqrt()
    contrast = ((1 - y) * distance.square() + y * F.relu(weights['margin'] - distance).square()).mean()
    total = detection + weights['type'] * category + weights['mask'] * (mask_bce + dice) + weights['contrast'] * contrast
    return total, {'detection': detection, 'type': category, 'mask': mask_bce + dice, 'contrast': contrast}
