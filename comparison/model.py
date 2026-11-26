"""Semantic correspondence with an explicit, color-sensitive comparison path."""
import torch
from torch import nn

class ComparisonModel(nn.Module):
    def __init__(self, dim=768, width=128, heads=4, dropout=0.1, use_color=True, matching='cross'):
        super().__init__()
        if matching not in ('cross', 'same_position', 'global'):
            raise ValueError('Unknown matching mode')
        self.use_color, self.matching = use_color, matching
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width), nn.GELU())
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.region = nn.Sequential(nn.Linear(width + 6, width), nn.GELU())
        self.compare = nn.Sequential(nn.Linear(3 * width + 18, width), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(width, width), nn.GELU())
        self.heatmap = nn.Linear(width, 1)
        self.pool = nn.Linear(width, 1)
        self.error = nn.Linear(width, 1)
        self.category = nn.Linear(width, 3)

    def forward(self, a, b, ca, cb, valid_a, valid_b, grid_a=None, grid_b=None):
        pa, pb = self.project(a), self.project(b)
        if not self.use_color:
            ca, cb = torch.zeros_like(ca), torch.zeros_like(cb)
        if self.matching == 'cross':
            matched, weights = self.attention(pb, pa, pa, key_padding_mask=~valid_a,
                                               need_weights=True, average_attn_weights=True)
            matched_color = weights @ ca
        elif self.matching == 'global':
            weights = valid_a.float() / valid_a.sum(1, keepdim=True)
            matched = (weights[..., None] * pa).sum(1, keepdim=True).expand_as(pb)
            matched_color = (weights[..., None] * ca).sum(1, keepdim=True).expand_as(cb)
        else:
            # Controlled ablation; never silently compare a shifted/rescaled token grid.
            if grid_a is None or grid_b is None or not torch.equal(grid_a, grid_b) or a.shape[1] != b.shape[1] or not torch.equal(valid_a, valid_b):
                raise ValueError('same_position ablation requires identical token grids')
            matched, matched_color = pa, ca
        diff = self.compare(torch.cat([pb, matched, (pb - matched).abs(), cb,
                                       matched_color, (cb - matched_color).abs()], -1))
        scores = self.pool(diff).squeeze(-1).masked_fill(~valid_b, float('-inf'))
        pooled = (scores.softmax(1)[..., None] * diff).sum(1)
        return dict(error=self.error(pooled).squeeze(-1), category=self.category(pooled),
                    heatmap=self.heatmap(diff).squeeze(-1),
                    region_b=self.region(torch.cat([pb, cb], -1)),
                    region_a=self.region(torch.cat([matched, matched_color], -1)))
