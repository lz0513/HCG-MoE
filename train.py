import argparse
import json
from pathlib import Path
import numpy as np
import logging
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader

from core.dataset import MMDataset
from core.metric import MetricsTop
from core.loss import compute_hcg_moe_loss
from core.scheduler import get_scheduler
from core.utils import setup_seed


ROOT = Path(__file__).resolve().parent

def parse_args():
    parser = argparse.ArgumentParser(description="Train HCG-MoE with validation-MAE checkpoint selection.")
    parser.add_argument("--config", "--config_file", dest="config_file", default="configs/mosi.yaml")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output", help="New run directory. Existing directories are never overwritten.")
    parser.add_argument("--data-path", help="Override the processed dataset pickle path.")
    parser.add_argument("--bert-path", help="Override the Hugging Face model identifier or local directory.")
    parser.add_argument("--log-test-each-epoch", action="store_true", help="Log test metrics for monitoring after validation selection.")
    parser.add_argument("--epochs", type=int, help="Override the number of epochs.")
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(device_arg)


def load_config(config_file):
    if not config_file:
        raise ValueError("--config_file cannot be empty. Use configs/mosi.yaml for the default run.")
    if not Path(config_file).is_absolute() and not Path(config_file).exists():
        config_file = str(ROOT / config_file)
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")
    with open(config_file, "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    if args is None:
        raise ValueError(f"Empty config file: {config_file}")
    data_path = Path(args["dataset"]["dataPath"]).expanduser()
    if not data_path.is_absolute():
        args["dataset"]["dataPath"] = str(ROOT / data_path)
    return args


def build_model(args):
    model_name = args["model"].get("name", "hcg-moe").lower()
    if model_name != "hcg-moe":
        raise ValueError(f"Expected an HCG-MoE configuration, got {model_name!r}.")

    from models.hcg_moe import HCGMoE
    return HCGMoE(args, num_classes=1)


def build_optimizer(model, args):
    base_cfg = args["base"]
    lr = base_cfg["lr"]
    bert_lr = base_cfg.get("bert_lr", lr)
    weight_decay = base_cfg["weight_decay"]

    if not hasattr(model, "bertmodel") or bert_lr == lr:
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )

    bert_param_ids = {id(param) for param in model.bertmodel.parameters()}
    bert_params = [param for param in model.bertmodel.parameters() if param.requires_grad]
    other_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in bert_param_ids
    ]

    param_groups = [{"params": other_params, "lr": lr, "weight_decay": weight_decay}]
    if bert_params:
        param_groups.append({"params": bert_params, "lr": bert_lr, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


def setup_logging(log_dir, config_name):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{config_name}_{timestamp}.log")

    logger = logging.getLogger("HCG-MoE")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info(f"Log file: {log_path}")
    return logger


def build_input(batch, device):
    return {key: batch[key].to(device) for key in ("text", "audio", "vision")}


def attach_train_label_mean(args, dataset):
    label_mean = float(dataset.labels["M"].mean())
    args["base"]["label_mean"] = label_mean
    args["model"]["hcg_moe"]["label_mean"] = label_mean


def train_one_epoch(args, model, train_loader, optimizer, epoch, metrics, device):
    y_pred, y_true = [], []
    loss_sums = {}

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for cur_iter, batch in enumerate(train_loader):
        labels = batch["labels"]["M"].to(device)

        output = model(build_input(batch, device), is_training=True)
        losses = compute_hcg_moe_loss(output, labels, args)
        if not torch.isfinite(losses['loss']):
            raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}, batch {cur_iter}')
        losses["loss"].backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f'Nonfinite gradient at epoch {epoch}, batch {cur_iter}')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        y_pred.append(output["sentiment_preds"].detach().cpu())
        y_true.append(labels.detach().cpu())

        for key, value in losses.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + (
                value.item() if isinstance(value, torch.Tensor) else float(value)
            )

    pred = torch.cat(y_pred).reshape(-1)
    true = torch.cat(y_true).reshape(-1)
    results = metrics(pred, true)
    loss_means = {key: value / (cur_iter + 1) for key, value in loss_sums.items()}
    print(f"Train Loss Epoch {epoch}: {loss_means}")
    return loss_means, results


def evaluate(args, model, eval_loader, epoch, metrics, device, split="valid"):
    y_pred, y_true = [], []
    loss_sum = 0.0
    mse_loss = nn.MSELoss()

    model.eval()
    with torch.no_grad():
        for cur_iter, batch in enumerate(eval_loader):
            eval_input = build_input(batch, device)
            labels = batch["labels"]["M"].to(device)

            output = model(eval_input, is_training=False)
            target = labels.to(device).float().view_as(output["sentiment_preds"])
            loss_sum += mse_loss(output["sentiment_preds"], target).item()

            y_pred.append(output["sentiment_preds"].detach().cpu())
            y_true.append(labels.detach().cpu())

    pred = torch.cat(y_pred).reshape(-1)
    true = torch.cat(y_true).reshape(-1)
    results = metrics(pred, true)
    loss_means = {"loss_task": loss_sum / (cur_iter + 1)}
    print(f"{split.capitalize()} Loss Epoch {epoch}: {loss_means}")
    return results



def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def collect_predictions(args, model, loader, device):
    model.eval()
    predictions, labels, ids = [], [], []
    analysis = {}
    with torch.inference_mode():
        for batch in loader:
            output = model(build_input(batch, device), is_training=False)
            predictions.append(output["sentiment_preds"].reshape(-1).cpu())
            labels.append(batch["labels"]["M"].reshape(-1).cpu())
            ids.extend(str(item) for item in batch["id"])
            for key, value in output.get("hcg_analysis", {}).items():
                if isinstance(value, torch.Tensor):
                    analysis.setdefault(key, []).append(value.detach().cpu().numpy())
    return torch.cat(predictions), torch.cat(labels), ids, {key: np.concatenate(value) for key, value in analysis.items()}


def save_evaluation(args, model, loader, device, output_dir, split="test"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred, labels, ids, analysis = collect_predictions(args, model, loader, device)
    metric = MetricsTop(args["base"]["train_mode"]).getMetics(args["dataset"]["datasetName"])
    results = {key: float(value) for key, value in metric(pred, labels).items()}
    results["MAE_unclipped"] = float(torch.mean(torch.abs(pred - labels)))
    results["n_samples"] = len(ids)
    results["split"] = split
    np.savez_compressed(output_dir / f"{split}_predictions.npz", prediction=pred.numpy(), label=labels.numpy(), ids=np.asarray(ids), **analysis)
    (output_dir / f"{split}_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    cli = parse_args()
    args = load_config(cli.config_file)
    seed = args["base"]["seed"] if cli.seed == -1 else cli.seed
    args["base"]["seed"] = seed
    if cli.log_test_each_epoch:
        args["base"]["log_test_each_epoch"] = True
    if cli.epochs is not None:
        args["base"]["n_epochs"] = cli.epochs
    if args["base"]["n_epochs"] < 1:
        raise ValueError("At least one epoch is required.")
    if cli.data_path:
        args["dataset"]["dataPath"] = str(Path(cli.data_path).expanduser().resolve())
    if cli.bert_path:
        args["model"]["feature_extractor"]["bert_pretrained"] = cli.bert_path
    if not Path(args["dataset"]["dataPath"]).is_file():
        raise FileNotFoundError(f"Processed dataset not found: {args['dataset']['dataPath']}. See README.md.")
    setup_seed(seed)
    device = resolve_device(cli.device)
    name = args["dataset"]["datasetName"]
    out = Path(cli.output) if cli.output else ROOT / "runs" / name / f"seed_{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(str(out), "train")
    logger.info("%s | device=%s | seed=%s | selection=validation MAE", args['model']['name'], device, seed)
    def loader(split):
        # Test logging must not consume training/dropout RNG between epochs.
        test_rng = torch.Generator().manual_seed(seed + 2027) if split == 'test' else None
        return DataLoader(MMDataset(args, mode=split), batch_size=args["base"]["batch_size"], num_workers=args["base"]["num_workers"], shuffle=split == "train", generator=test_rng)
    train_loader, valid_loader = loader("train"), loader("valid")
    log_test = args['base'].get('log_test_each_epoch', False)
    test_loader = loader('test') if log_test else None
    attach_train_label_mean(args, train_loader.dataset)
    (out / "config.yaml").write_text(yaml.safe_dump(args, sort_keys=False), encoding="utf-8")
    model = build_model(args).to(device)
    optimizer = build_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args)
    dataset_metric = MetricsTop(args['base']['train_mode']).getMetics(name)
    def selection_metric(pred, true):
        values = {k: float(v) for k,v in dataset_metric(pred, true).items()}
        # Preserve dataset-specific conventions, but select by raw unrounded MAE.
        values['MAE'] = float(torch.mean(torch.abs(pred.reshape(-1) - true.reshape(-1))))
        return values
    best = float("inf")
    best_epoch = None
    checkpoint = out / "best_validation_MAE.pth"
    for epoch in range(1, args["base"]["n_epochs"] + 1):
        start = time.time()
        loss, train_metrics = train_one_epoch(args, model, train_loader, optimizer, epoch, selection_metric, device)
        valid_metrics = evaluate(args, model, valid_loader, epoch, selection_metric, device)
        score = valid_metrics["MAE"]
        if not np.isfinite(score):
            raise RuntimeError("Validation MAE became non-finite.")
        if score < best:
            best, best_epoch = score, epoch
            torch.save({"state_dict": model.state_dict(), "config": args, "epoch_completed": epoch, "selection_split": "valid", "selection_metric": "MAE", "selection_value": score}, checkpoint)
        test_metrics = evaluate(args, model, test_loader, epoch, selection_metric, device, split='test') if log_test else None
        record = {"epoch": epoch, "loss": loss, "train": train_metrics, "valid": valid_metrics, "best_epoch": best_epoch, "seconds": time.time() - start}
        if test_metrics is not None:
            record['test'] = test_metrics
            record['test_used_for_selection'] = False
        with (out / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logger.info("Epoch %s | train MAE=%.6f | valid MAE=%.6f | best epoch=%s", epoch, train_metrics["MAE"], score, best_epoch)
        logger.info('Epoch %s | Train metrics=%s', epoch, json.dumps(train_metrics))
        logger.info('Epoch %s | Valid metrics=%s', epoch, json.dumps(valid_metrics))
        if test_metrics is not None:
            logger.info('Epoch %s | Test metrics=%s | monitoring only', epoch, json.dumps(test_metrics))
        scheduler.step()
    selected = load_checkpoint(checkpoint, device)
    model.load_state_dict(selected["state_dict"], strict=True)
    del selected
    results = save_evaluation(args, model, test_loader if test_loader is not None else loader("test"), device, out)
    logger.info("Best validation epoch=%s MAE=%.6f | final test=%s", best_epoch, best, results)
    print(json.dumps({"run_directory": str(out.resolve()), "best_validation_epoch": best_epoch, "best_validation_MAE": best, "test": results}, indent=2))


if __name__ == "__main__":
    main()
