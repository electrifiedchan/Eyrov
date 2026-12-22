"""Models compared in this project, with shared preprocessing.

All image models see greyscale input (replicated to 3 channels), at training and at test time:
the training data (KTH) is greyscale, so this removes colour as a train/test difference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

DINO_NAME = "vit_small_patch16_dinov3.lvd1689m"
MOBILENET_NAME = "mobilenetv3_large_100.ra_in1k"
SIGLIP_NAME, SIGLIP_TAG = "ViT-B-16-SigLIP2", "webli"


def to_pil_gray(img_bgr: np.ndarray) -> Image.Image:
    """OpenCV BGR array -> 3-channel greyscale PIL image."""
    gray = (0.114 * img_bgr[..., 0] + 0.587 * img_bgr[..., 1] + 0.299 * img_bgr[..., 2]).astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1))


def eval_transform(size: int = 224):
    from torchvision import transforms as T

    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(size: int = 224):
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------------------------
# Frozen DINOv3 encoder
# --------------------------------------------------------------------------------------------
class DinoEncoder:
    def __init__(self, name: str = DINO_NAME, size: int = 224):
        import timm

        self.model = timm.create_model(name, pretrained=True, num_classes=0).eval().to(DEVICE)
        self.tf = eval_transform(size)

    @torch.no_grad()
    def __call__(self, images_bgr: list[np.ndarray], flip_tta: bool = True) -> np.ndarray:
        x = torch.stack([self.tf(to_pil_gray(im)) for im in images_bgr]).to(DEVICE)
        f = self.model(x)
        if flip_tta:
            f = (f + self.model(torch.flip(x, dims=[3]))) / 2
        return nn.functional.normalize(f, dim=1).cpu().numpy()


# --------------------------------------------------------------------------------------------
# Small trainable heads (linear probe on DINO features, MLP on pose features)
# --------------------------------------------------------------------------------------------
class Head(nn.Module):
    """Standardise -> (MLP | linear) -> 2 logits. Normalisation stats are stored in the module."""

    def __init__(self, dim: int, hidden: int = 0, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.net = (nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))
                    if hidden else nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2)))
        self.config = {"dim": dim, "hidden": hidden, "dropout": dropout}

    def forward(self, x):
        return self.net((x - self.mu) / self.sd)

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        return torch.softmax(self(torch.as_tensor(X, dtype=torch.float32, device=self.mu.device)), 1)[:, 1].cpu().numpy()

    def save(self, path: Path):
        torch.save({"config": self.config, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "Head":
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        head = cls(**ckpt["config"]).to(DEVICE)
        head.load_state_dict(ckpt["state"])
        return head.eval()


def train_head(X: np.ndarray, y: np.ndarray, hidden: int = 0, epochs: int = 300, lr: float = 1e-2,
               weight_decay: float = 1e-2, dropout: float = 0.2, seed: int = 0) -> Head:
    torch.manual_seed(seed)
    head = Head(X.shape[1], hidden, dropout).to(DEVICE)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    head.mu.copy_(Xt.mean(0))
    head.sd.copy_(Xt.std(0) + 1e-6)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    head.train()
    for _ in range(epochs):  # full-batch: the datasets are tiny
        opt.zero_grad()
        nn.functional.cross_entropy(head(Xt), yt).backward()
        opt.step()
    return head.eval()


# --------------------------------------------------------------------------------------------
# Fine-tuned MobileNetV3 (the "standard" baseline)
# --------------------------------------------------------------------------------------------
class _ImageDataset(torch.utils.data.Dataset):
    def __init__(self, images_bgr, labels, tf):
        self.images, self.labels, self.tf = images_bgr, labels, tf

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(to_pil_gray(self.images[i])), int(self.labels[i])


def finetune_mobilenet(images_bgr, labels, epochs: int = 15, lr: float = 3e-4, batch: int = 16, seed: int = 0):
    import timm

    torch.manual_seed(seed)
    model = timm.create_model(MOBILENET_NAME, pretrained=True, num_classes=2).to(DEVICE)
    loader = torch.utils.data.DataLoader(_ImageDataset(images_bgr, labels, train_transform()), batch_size=batch,
                                         shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader))
    from tqdm import tqdm

    model.train()
    epochs_bar = tqdm(range(epochs), desc=f"  MobileNet seed {seed}", unit="epoch", leave=False, position=1)
    for _ in epochs_bar:
        losses, correct, seen = [], 0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = nn.functional.cross_entropy(out, y, label_smoothing=0.1)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        epochs_bar.set_postfix(loss=f"{np.mean(losses):.3f}", train_acc=f"{100 * correct / seen:.0f}%")
    return model.eval()


@torch.no_grad()
def mobilenet_proba(model, images_bgr) -> np.ndarray:
    tf = eval_transform()
    out = []
    for i in range(0, len(images_bgr), 32):
        x = torch.stack([tf(to_pil_gray(im)) for im in images_bgr[i : i + 32]]).to(DEVICE)
        out.append(torch.softmax(model(x), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------------------------
# Zero-shot SigLIP 2 (no training at all)
# --------------------------------------------------------------------------------------------
PROMPTS = {
    "standing": ["a photo of a person standing still", "a person standing in place", "a person standing and waiting"],
    "walking": ["a photo of a person walking", "a person walking, mid-stride", "a pedestrian walking"],
}


class ZeroShotSigLIP:
    def __init__(self):
        import open_clip

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(SIGLIP_NAME, pretrained=SIGLIP_TAG)
        self.model = self.model.eval().to(DEVICE)
        tok = open_clip.get_tokenizer(SIGLIP_NAME)
        with torch.no_grad():
            cls = []
            for c in ("standing", "walking"):
                t = nn.functional.normalize(self.model.encode_text(tok(PROMPTS[c]).to(DEVICE)), dim=-1).mean(0)
                cls.append(nn.functional.normalize(t, dim=0))
            self.text = torch.stack(cls)

    @torch.no_grad()
    def predict_proba(self, images_bgr) -> np.ndarray:
        out = []
        for i in range(0, len(images_bgr), 32):
            x = torch.stack([self.preprocess(to_pil_gray(im)) for im in images_bgr[i : i + 32]]).to(DEVICE)
            f = nn.functional.normalize(self.model.encode_image(x), dim=-1)
            logits = self.model.logit_scale.exp() * f @ self.text.T
            out.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        return np.concatenate(out)
