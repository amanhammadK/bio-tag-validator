import torch
import torch.nn as nn
from transformers import AutoModelForTokenClassification

class XLMRobertaNER(nn.Module):
    def __init__(self, model_name="xlm-roberta-base", num_labels=9):
        super().__init__()
        # Use token classification head on top of XLM-R
        self.model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)
        
    def forward(self, input_ids, attention_mask=None):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # Logits shape: (batch_size, seq_len, num_labels)
        return outputs.logits
