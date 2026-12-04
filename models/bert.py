import torch
import torch.nn as nn
from pathlib import Path


def _patch_transformers_grouped_mm_import():
    """Skip an optional Transformers MoE custom op that older torch cannot infer."""
    if not all(
        hasattr(torch.library, name)
        for name in ("custom_op", "register_fake", "register_autograd")
    ):
        return

    original_custom_op = torch.library.custom_op
    original_register_fake = torch.library.register_fake
    original_register_autograd = torch.library.register_autograd

    def safe_custom_op(name, fn=None, **kwargs):
        try:
            return original_custom_op(name, fn, **kwargs)
        except ValueError as exc:
            if name == "transformers::grouped_mm_fallback" and "unsupported type torch.Tensor" in str(exc):
                if fn is not None:
                    return fn
                return lambda f: f
            raise

    def safe_register_fake(name, fn=None, *args, **kwargs):
        try:
            return original_register_fake(name, fn, *args, **kwargs)
        except RuntimeError:
            if name == "transformers::grouped_mm_fallback":
                if fn is not None:
                    return fn
                return lambda f: f
            raise

    def safe_register_autograd(name, backward, *args, **kwargs):
        try:
            return original_register_autograd(name, backward, *args, **kwargs)
        except (AttributeError, RuntimeError):
            if name == "transformers::grouped_mm_fallback":
                return None
            raise

    torch.library.custom_op = safe_custom_op
    torch.library.register_fake = safe_register_fake
    torch.library.register_autograd = safe_register_autograd


_patch_transformers_grouped_mm_import()
from transformers import BertModel, BertTokenizer
__all__ = ['BertTextEncoder']

class BertTextEncoder(nn.Module):
    def __init__(self, use_finetune=False, pretrained='bert-base-chinese', model_dir='./hf-model'):
        super().__init__()

        pretrained_path, local_only = self._resolve_pretrained_path(pretrained, model_dir)
        self.tokenizer = BertTokenizer.from_pretrained(
            pretrained_path,
            cache_dir=model_dir,
            local_files_only=local_only,
        )
        self.model = BertModel.from_pretrained(
            pretrained_path,
            cache_dir=model_dir,
            local_files_only=local_only,
        )
        self.use_finetune = use_finetune

    @staticmethod
    def _resolve_pretrained_path(pretrained, model_dir):
        explicit_path = Path(pretrained).expanduser()
        if explicit_path.is_dir():
            return str(explicit_path.resolve()), True
        if model_dir is None:
            return pretrained, False
        model_root = Path(model_dir).expanduser()
        direct_path = model_root / pretrained
        if direct_path.exists():
            return str(direct_path), True

        cache_root = model_root / f"models--{pretrained.replace('/', '--')}"
        ref_path = cache_root / "refs" / "main"
        if ref_path.exists():
            snapshot = ref_path.read_text(encoding="utf-8").strip()
            snapshot_path = cache_root / "snapshots" / snapshot
            if snapshot_path.exists():
                return str(snapshot_path), True

        snapshots_root = cache_root / "snapshots"
        if snapshots_root.exists():
            snapshots = [path for path in snapshots_root.iterdir() if path.is_dir()]
            if snapshots:
                return str(sorted(snapshots)[-1]), True

        return pretrained, False
    
    def get_tokenizer(self):
        return self.tokenizer

    def forward(self, text):
        """
        text: (batch_size, 3, seq_len)
        3: input_ids, input_mask, segment_ids
        input_ids: input_ids,
        input_mask: attention_mask,
        segment_ids: token_type_ids
        """
        input_ids, input_mask, segment_ids = text[:,0,:].long(), text[:,1,:].float(), text[:,2,:].long()
        if self.use_finetune:
            last_hidden_states = self.model(input_ids=input_ids,
                                            attention_mask=input_mask,
                                            token_type_ids=segment_ids)[0]  # Models outputs are now tuples
        else:
            with torch.no_grad():
                last_hidden_states = self.model(input_ids=input_ids,
                                                attention_mask=input_mask,
                                                token_type_ids=segment_ids)[0]  # Models outputs are now tuples
        return last_hidden_states
