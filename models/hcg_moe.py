import torch
import torch.nn as nn
import torch.nn.functional as F

from .bert import BertTextEncoder


COALITION_ORDER = ("empty", "l", "a", "v", "la", "lv", "av", "lav")
NONEMPTY_COALITIONS = ("l", "a", "v", "la", "lv", "av", "lav")
COALITION_TO_INDEX = {name: idx for idx, name in enumerate(COALITION_ORDER)}
COALITION_ORDER_ID = {
    "empty": 0,
    "l": 1,
    "a": 1,
    "v": 1,
    "la": 2,
    "lv": 2,
    "av": 2,
    "lav": 3,
}


class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
        )

    def forward(self, x):
        weight = torch.softmax(self.score(x).squeeze(-1), dim=-1)
        return (x * weight.unsqueeze(-1)).sum(dim=1)


class CoalitionBuilder(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        pair_input_dim = 4 * dim
        triple_input_dim = 6 * dim
        self.single_norm = nn.LayerNorm(dim)
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(pair_input_dim),
            nn.Linear(pair_input_dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )
        self.triple_mlp = nn.Sequential(
            nn.LayerNorm(triple_input_dim),
            nn.Linear(triple_input_dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def _pair(self, left, right):
        pair_input = torch.cat([left, right, left - right, left * right], dim=-1)
        return self.pair_mlp(pair_input)

    def forward(self, modality_vectors):
        h_l = self.single_norm(modality_vectors["l"])
        h_a = self.single_norm(modality_vectors["a"])
        h_v = self.single_norm(modality_vectors["v"])
        h_la = self._pair(h_l, h_a)
        h_lv = self._pair(h_l, h_v)
        h_av = self._pair(h_a, h_v)
        triple_input = torch.cat([h_l, h_a, h_v, h_la, h_lv, h_av], dim=-1)
        h_lav = self.triple_mlp(triple_input)
        return {
            "l": h_l,
            "a": h_a,
            "v": h_v,
            "la": h_la,
            "lv": h_lv,
            "av": h_av,
            "lav": h_lav,
        }


class ScalarExpert(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class OrderMoEValueEstimator(nn.Module):
    def __init__(self, dim, num_experts, dropout=0.1):
        super().__init__()
        self.router = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, num_experts),
        )
        self.experts = nn.ModuleList(
            [
                ScalarExpert(dim, dropout)
                for _ in range(num_experts)
            ]
        )

        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(self, x):
        weight = torch.softmax(self.router(x), dim=-1)
        expert_value = torch.stack(
            [
                expert(x)
                for expert in self.experts
            ],
            dim=-1,
        )
        value = (weight * expert_value).sum(dim=-1)
        return value, weight, expert_value


class OrderConditionedMoEValues(nn.Module):
    def __init__(self, dim, experts_per_order, dropout=0.1):
        super().__init__()
        self.first = OrderMoEValueEstimator(dim, experts_per_order[0], dropout)
        self.second = OrderMoEValueEstimator(dim, experts_per_order[1], dropout)
        self.third = OrderMoEValueEstimator(dim, experts_per_order[2], dropout)

    def forward(self, coalitions, baseline):
        bsz = coalitions["l"].size(0)
        baseline = baseline.to(
            device=coalitions["l"].device,
            dtype=coalitions["l"].dtype,
        ).expand(bsz)

        values = {"empty": baseline}
        weights = {}
        expert_values = {}
        for name in ("l", "a", "v"):
            values[name], weights[name], expert_values[name] = self.first(coalitions[name])
        for name in ("la", "lv", "av"):
            values[name], weights[name], expert_values[name] = self.second(coalitions[name])
        values["lav"], weights["lav"], expert_values["lav"] = self.third(coalitions["lav"])
        return values, {
            "weights": weights,
            "expert_values": expert_values,
        }


class BipolarCapacityReadout(nn.Module):
    def __init__(
        self,
        dim,
        delta=0.3,
        dropout=0.1,
    ):
        super().__init__()
        self.delta = delta
        self.coalition_embeddings = nn.Parameter(torch.randn(len(COALITION_ORDER), dim) * 0.02)
        self.order_embeddings = nn.Parameter(torch.randn(4, dim) * 0.02)
        input_dim = 4 * dim + 1
        self.capacity_nets = nn.ModuleList(
            [
                nn.Identity(),
                self._make_capacity_net(input_dim, dim, dropout),
                self._make_capacity_net(input_dim, dim, dropout),
                self._make_capacity_net(input_dim, dim, dropout),
            ]
        )

    @staticmethod
    def _make_capacity_net(input_dim, dim, dropout):
        net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 2),
        )
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return net

    def forward(self, coalitions, dividends, baseline, global_context_override=None):
        bsz = next(iter(coalitions.values())).size(0)
        global_context = coalitions["lav"] if global_context_override is None else global_context_override
        if global_context.shape != coalitions["lav"].shape:
            raise ValueError("Global context must match the tri-modal coalition shape.")
        baseline = baseline.to(
            device=next(iter(coalitions.values())).device,
            dtype=next(iter(coalitions.values())).dtype,
        ).expand(bsz)
        pred = baseline
        mu_pos_list = []
        mu_neg_list = []
        calibrated = []

        for name in NONEMPTY_COALITIONS:
            order_id = COALITION_ORDER_ID[name]
            coalition_idx = COALITION_TO_INDEX[name]
            dividend = dividends[name]
            coalition_emb = self.coalition_embeddings[coalition_idx].unsqueeze(0).expand(bsz, -1)
            order_emb = self.order_embeddings[order_id].unsqueeze(0).expand(bsz, -1)
            readout_input = torch.cat(
                [coalitions[name], global_context, dividend.unsqueeze(-1), coalition_emb, order_emb],
                dim=-1,
            )
            mu_raw = self.capacity_nets[order_id](readout_input)
            mu = 1.0 + self.delta * torch.tanh(mu_raw)
            mu_pos = mu[:, 0]
            mu_neg = mu[:, 1]
            pos = F.relu(dividend)
            neg = F.relu(-dividend)
            contribution = mu_pos * pos - mu_neg * neg
            pred = pred + contribution
            mu_pos_list.append(mu_pos)
            mu_neg_list.append(mu_neg)
            calibrated.append(contribution)

        mu_pos = torch.stack(mu_pos_list, dim=1)
        mu_neg = torch.stack(mu_neg_list, dim=1)
        capacity_reg = ((mu_pos - 1.0).pow(2) + (mu_neg - 1.0).pow(2)).mean()
        return pred.unsqueeze(-1), {
            "mu_pos": mu_pos,
            "mu_neg": mu_neg,
            "calibrated_contributions": torch.stack(calibrated, dim=1),
            "capacity_reg": capacity_reg,
        }


class HCGMoE(nn.Module):
    """HCG-MoE for multimodal sentiment regression."""

    def __init__(self, args, num_classes=1):
        super().__init__()
        if num_classes != 1:
            raise ValueError("HCG-MoE currently supports regression with num_classes=1.")

        self.args = args
        model_cfg = args["model"]
        feature_cfg = model_cfg["feature_extractor"]
        cfg = model_cfg["hcg_moe"]
        full_model = {
            "pair_mode": "interaction", "triple_mode": "with_pair",
            "value_estimator": "order_moe", "readout_type": "capacity",
            "capacity_use_global_context": True, "capacity_use_order_embedding": True,
        }
        for key, expected in full_model.items():
            if cfg.get(key, expected) != expected:
                raise ValueError(f"Full HCG-MoE requires {key}={expected!r}.")
        dim = cfg.get("interaction_dim", feature_cfg["hidden_dims"][0])
        dropout = cfg.get("dropout", 0.1)
        label_mean = cfg.get("label_mean", args.get("base", {}).get("label_mean", 0.0))

        self.bertmodel = BertTextEncoder(
            use_finetune=cfg.get("bert_finetune", True),
            pretrained=feature_cfg["bert_pretrained"],
            model_dir=feature_cfg.get("bert_cache_dir", None),
        )
        self.proj_l = self._make_modality_encoder(feature_cfg["input_dims"][0], dim)
        self.proj_a = self._make_modality_encoder(feature_cfg["input_dims"][2], dim)
        self.proj_v = self._make_modality_encoder(feature_cfg["input_dims"][1], dim)
        self.pool_l = AttnPool(dim)
        self.pool_a = AttnPool(dim)
        self.pool_v = AttnPool(dim)
        self.dropout = nn.Dropout(dropout)
        self.coalition_builder = CoalitionBuilder(dim, dropout=dropout)
        experts_per_order = (
            cfg.get("first_order_experts", 2),
            cfg.get("second_order_experts", 3),
            cfg.get("third_order_experts", 2),
        )
        self.value_moe = OrderConditionedMoEValues(dim, experts_per_order, dropout)
        self.capacity_readout = BipolarCapacityReadout(
            dim, delta=cfg.get("capacity_delta", 0.3), dropout=dropout
        )
        self.decision_baseline = nn.Parameter(
            torch.tensor(float(label_mean), dtype=torch.float32)
        )

    @staticmethod
    def _make_modality_encoder(input_dim, dim):
        return nn.Sequential(
            nn.Linear(input_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

    def _encode_modalities(self, complete_input):
        text = complete_input["text"]
        vision = complete_input["vision"]
        audio = complete_input["audio"]
        h_l = self.pool_l(self.dropout(self.proj_l(self.bertmodel(text))))
        h_a = self.pool_a(self.dropout(self.proj_a(audio)))
        h_v = self.pool_v(self.dropout(self.proj_v(vision)))
        return {"l": h_l, "a": h_a, "v": h_v}

    def _harsanyi_dividends(self, values):
        b0 = values["empty"]
        dividends = {}
        dividends["empty"] = b0
        dividends["l"] = values["l"] - b0
        dividends["a"] = values["a"] - b0
        dividends["v"] = values["v"] - b0
        dividends["la"] = values["la"] - values["l"] - values["a"] + b0
        dividends["lv"] = values["lv"] - values["l"] - values["v"] + b0
        dividends["av"] = values["av"] - values["a"] - values["v"] + b0
        dividends["lav"] = (
            values["lav"]
            - values["la"]
            - values["lv"]
            - values["av"]
            + values["l"]
            + values["a"]
            + values["v"]
            - b0
        )
        return dividends

    def forward(self, complete_input, is_training=True):
        modality_vectors = self._encode_modalities(complete_input)

        coalitions = self.coalition_builder(modality_vectors)
        values, _ = self.value_moe(coalitions, self.decision_baseline)

        dividends = self._harsanyi_dividends(values)
        sentiment_preds, capacity_info = self.capacity_readout(
            coalitions,
            dividends,
            self.decision_baseline,
        )
        game_preds = values["lav"].unsqueeze(-1)
        coalition_values = torch.stack(
            [values[name] for name in COALITION_ORDER],
            dim=1,
        )

        hcg_analysis = {
            'coalition_order': COALITION_ORDER,
            'nonempty_coalitions': NONEMPTY_COALITIONS,
            'values': coalition_values,
            'dividends': torch.stack([dividends[name] for name in COALITION_ORDER], dim=1),
            'mu_pos': capacity_info.get('mu_pos'),
            'mu_neg': capacity_info.get('mu_neg'),
            'calibrated_contributions': capacity_info.get('calibrated_contributions'),
        }

        return {
            'sentiment_preds': sentiment_preds,
            'hcg_analysis': hcg_analysis,
            'loss_aux': {
                'game_preds': game_preds,
                'coalition_values': coalition_values,
                'capacity_reg': capacity_info['capacity_reg'],
            },
        }
