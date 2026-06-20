import torch
import torch.nn as nn
from transformers import BertModel

class ToxicModel(nn.Module):
    def __init__(self):
        super(ToxicModel, self).__init__()
        
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(768, 6)  # 6 toxicity labels

    def forward(self, input_ids, attention_mask):
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_output = output.pooler_output  # [CLS] token

        x = self.dropout(cls_output)
        x = self.fc(x)

        return x
