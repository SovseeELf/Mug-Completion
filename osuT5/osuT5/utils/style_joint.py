"""Explicit, bounded P5/style joint fine-tuning; no architecture changes."""
import math


def configure_style_joint(model, data):
    count = int(getattr(data, 'style_joint_decoder_layers', 0))
    if count == 0:
        return []
    if (not hasattr(model, 'style_context_encoder') or hasattr(model, 'condition_fusion')
            or int(getattr(data, 'style_context_revision', 0)) != 1):
        raise ValueError('Joint training requires the original P5/style model')
    decoder = model.get_decoder()
    if not 1 <= count <= len(decoder.layers):
        raise ValueError('Joint decoder layer count exceeds this model')
    selected = {id(p) for layer in decoder.layers[-count:] for p in layer.parameters()}
    selected.update(id(p) for p in decoder.layer_norm.parameters())
    names = []
    for name, param in model.named_parameters():
        enabled = name.startswith(('style_context_encoder.', 'style_context_reader.','anchor_context_encoder.')) or id(param) in selected
        param.requires_grad_(enabled)
        if enabled:
            names.append(name)
    return names


def joint_parameter_groups(model, args):
    configure_style_joint(model, args.data)
    backbone_lr = float(args.optim.style_joint_backbone_lr)
    if not math.isfinite(backbone_lr) or not 0 < backbone_lr <= args.optim.base_lr:
        raise ValueError('Joint backbone LR must be positive and no higher than style LR')
    groups = []
    no_decay = ('bias', 'LayerNorm', 'layernorm', 'layer_norm', 'ln')
    for role,lr in (('anchor',getattr(args.optim,'anchor_context_lr',1e-4)),('style',args.optim.base_lr),('decoder',backbone_lr)):
        for decay in (True, False):
            def parameter_role(name):
                return 'anchor' if name.startswith('anchor_context_encoder.') or '.anchor_context.' in name else 'style' if name.startswith(('style_context_encoder.','style_context_reader.')) else 'decoder'
            params = [p for name, p in model.named_parameters() if p.requires_grad and parameter_role(name)==role
                      and (not any(key in name for key in no_decay)) == decay]
            if params:
                groups.append(dict(params=params, lr=lr,
                    weight_decay=args.optim.weight_decay if decay else 0.,
                    group_name=role+('_decay' if decay else '_no_decay')))
    return groups
