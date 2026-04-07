import torch
import torch.nn as nn

class CheXagentSigLIPBinary(nn.Module):
    def __init__(self, vision_encoder):
        super().__init__()

        self.vision_encoder = vision_encoder
        in_dim = vision_encoder.config.hidden_size

        self.view_embedding = nn.Embedding(3, 8)
        self.sex_embedding  = nn.Embedding(2, 4)

        self.pooling_attn_weights = None  

        self.vision_encoder.head.attention.register_forward_hook(
            self._pooling_attn_hook
        )
       

        # Binary classifier head
        self.classifier = nn.Sequential(
            nn.Linear(in_dim +8 + 4 ,256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def _pooling_attn_hook(self, module, input, output):
        # output = (attn_output, attn_weights)
        self.pooling_attn_weights = output[1]  

    def forward(self, inputs, view, sex):
        outputs = self.vision_encoder(pixel_values=inputs,output_attentions = True,return_dict = True)
        attention = outputs.attentions
        embeddings = outputs.pooler_output   

        view_emb = self.view_embedding(view)
        sex_emb  = self.sex_embedding(sex)

        combined = torch.cat([embeddings, view_emb, sex_emb], dim=1)
        logits = self.classifier(combined)     
        
        return logits,attention,self.pooling_attn_weights