import torch
import torch.nn as nn

class LSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.x_proj = nn.Linear(input_size, 4* hidden_size)
        self.h_proj = nn.Linear(hidden_size, 4*hidden_size)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (hidden state, cell state), both float32 tensors of shape (batch, hidden_size).
        """
        z = self.x_proj(x) + self.h_proj(h_prev)
        z_i, z_f, z_g, z_o = z.chunk(4, dim=-1)

        i = torch.sigmoid(z_i)
        f = torch.sigmoid(z_f)
        g = torch.tanh(z_g)
        o = torch.sigmoid(z_o)

        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h.float(), c.float()
