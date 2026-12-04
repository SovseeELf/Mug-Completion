"""Internal text-conditioning pilot; frozen P5/style, trainable text reader only."""
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput


class TextPilotReader(nn.Module):
    def __init__(self, hidden_size, text_size=512, dim=192, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.query = nn.Linear(hidden_size, dim)
        self.text = nn.Linear(text_size, dim)
        self.scope_position = nn.Linear(2, dim, bias=False)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.output = nn.Linear(dim, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, states, text_states, mask, current_length, scope_position=None):
        if text_states is None:
            return states
        if text_states.ndim != 3 or mask.shape != text_states.shape[:2] or not mask.any(dim=1).all():
            raise ValueError('Invalid text memory or empty token mask')
        if not torch.is_grad_enabled() and self.gate.item() == 0:
            return states
        current = states[:, :current_length]
        memory = self.text(text_states)
        query = self.query(self.norm(current))
        if scope_position is not None:
            query = query + self.scope_position(scope_position.to(query.dtype))
        read = self.attention(query, memory, memory,
                              key_padding_mask=~mask.bool(), need_weights=False)[0]
        changed = current + self.gate.tanh().to(current.dtype) * self.output(read).to(current.dtype)
        return torch.cat((changed, states[:, current_length:]), dim=1)


def condition_encoder(model, frozen_states, text_states, mask, scope_position=None):
    """References keep their original states; only the current audio reads text."""
    changed = model.text_pilot_reader(frozen_states, text_states, mask,
        model.transformer.config.max_source_positions, scope_position)
    return BaseModelOutput(last_hidden_state=changed)
