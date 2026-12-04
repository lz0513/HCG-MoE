import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_item(value):
    return value.detach().item() if hasattr(value, "detach") else value


def compute_hcg_moe_loss(output, labels, args):
    preds = output["sentiment_preds"]
    y = labels.to(preds.device).float().view_as(preds)
    base_cfg = args.get("base", {})

    loss_type = base_cfg.get("task_loss", "mse").lower()
    if loss_type == "mse":
        loss_task = F.mse_loss(preds, y)
    elif loss_type == "smooth_l1":
        reg_loss = nn.SmoothL1Loss(beta=base_cfg.get("smooth_l1_beta", 1.0))
        loss_task = reg_loss(preds, y)
    else:
        raise ValueError(f"Unsupported task_loss: {loss_type}")

    loss_aux = output.get("loss_aux", {})
    lambda_game = base_cfg.get("lambda_game", 0.0)
    game_preds = loss_aux.get("game_preds")
    loss_game = (
        F.mse_loss(game_preds, y)
        if lambda_game > 0.0 and isinstance(game_preds, torch.Tensor)
        else preds.new_tensor(0.0)
    )

    coalition_values = loss_aux.get("coalition_values")
    if base_cfg.get("coalition_supervision", "order_weighted") != "order_weighted" or base_cfg.get("lambda_value", 0.0):
        raise ValueError("Full HCG-MoE uses order-weighted low-order coalition supervision.")

    lambda_coal = base_cfg.get("lambda_coal", 0.0)
    if lambda_coal > 0.0 and isinstance(coalition_values, torch.Tensor):
        alpha_1 = base_cfg.get("coal_alpha1", 0.5)
        alpha_2 = base_cfg.get("coal_alpha2", 1.0)
        label_scalar = y.squeeze(-1)
        unimodal = coalition_values[:, 1:4]
        pairwise = coalition_values[:, 4:7]
        loss_uni = F.mse_loss(unimodal, label_scalar.unsqueeze(1).expand_as(unimodal))
        loss_pair = F.mse_loss(pairwise, label_scalar.unsqueeze(1).expand_as(pairwise))
        loss_coal = alpha_1 * loss_uni + alpha_2 * loss_pair
    else:
        loss_coal = preds.new_tensor(0.0)

    loss_total = loss_task + lambda_game * loss_game + lambda_coal * loss_coal

    return {
        "loss": loss_total,
        "task": _to_item(loss_task),
        "game": _to_item(loss_game),
        "coal": _to_item(loss_coal),
    }

