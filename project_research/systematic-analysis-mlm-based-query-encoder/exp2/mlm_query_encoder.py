import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer


class QueryEncoder(nn.Module):
    def __init__(self, model_name, mode="full"):
        super().__init__()
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.mode = mode

    def forward(self, input_ids, attention_mask):
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits

        weights = torch.log1p(F.relu(logits))
        weights = weights * attention_mask.unsqueeze(-1)
        weights = weights.amax(dim=1)

        if self.mode == "weighting":
            mask = torch.zeros_like(weights, dtype=torch.bool)
            mask.scatter_(1, input_ids, True)
            mask[:, self.tokenizer.all_special_ids] = False
            weights = weights * mask

        return weights
