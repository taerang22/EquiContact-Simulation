import torch
import torch.nn as nn

try:
    import clip  # openai-clip
except ImportError:
    clip = None


class CLIPTextEncoder(nn.Module):
    """
    Returns a single embedding vector per prompt.
    Uses OpenAI CLIP RN50 (text encoder).
    """
    def __init__(self, device, model_name="RN50", freeze=True):
        super().__init__()
        if clip is None:
            raise ImportError("openai-clip is not installed. Try: pip install git+https://github.com/openai/CLIP.git")

        self.device = device
        self.model, _ = clip.load(model_name, device=device, jit=False)
        self.freeze = freeze

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    @torch.no_grad()
    def encode_text(self, texts):
        # texts: list[str]
        tokens = clip.tokenize(texts).to(self.device)
        feats = self.model.encode_text(tokens)  # (N, D)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def forward(self, texts):
        if self.freeze:
            return self.encode_text(texts)
        else:
            tokens = clip.tokenize(texts).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats
