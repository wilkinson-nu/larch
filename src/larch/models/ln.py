import torch.nn as nn
import MinkowskiEngine as ME

class MinkowskiLayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        return ME.SparseTensor(
            features=self.ln(x.F),
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )
