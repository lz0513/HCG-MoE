"""Load the complete text, audio and visual inputs used in the HCG-MoE paper."""
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


class MMDataset(Dataset):
    def __init__(self, args, mode="train"):
        base = args["base"]
        if (base.get("use_missing") or base.get("complete_to_missing")
                or any(base.get(key, "full") not in {"full", "complete"}
                       for key in ("train_input_mode", "eval_input_mode"))):
            raise ValueError("The paper configurations use full-modality input.")
        with open(args["dataset"]["dataPath"], "rb") as handle:
            split = pickle.load(handle)[mode]

        self.text = split["text_bert"].astype(np.float32)
        self.audio = split["audio"].astype(np.float32)
        self.vision = split["vision"].astype(np.float32)
        self.audio[self.audio == -np.inf] = 0
        self.labels = {"M": split["regression_labels"].astype(np.float32)}
        self.ids = split["id"]

    def __len__(self):
        return len(self.labels["M"])

    def __getitem__(self, index):
        return {
            "id": self.ids[index],
            "text": torch.from_numpy(self.text[index]),
            "audio": torch.from_numpy(self.audio[index]),
            "vision": torch.from_numpy(self.vision[index]),
            "labels": {"M": torch.from_numpy(self.labels["M"][index].reshape(-1))},
        }
