"""
reid.py
OSNet person Re-Identification embedding extractor. OSNet only extracts features;
it does NOT assign Person IDs.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import OSNET_INPUT_SIZE, OSNET_EMBEDDING_DIM, OSNET_WEIGHTS_PATH, DEVICE

class _ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class _OSBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        mid_ch = out_ch // 4
        self.branch1 = _ConvBNReLU(in_ch, mid_ch, 1,stride, 0)
        self.branch2 = nn.Sequential(
            _ConvBNReLU(in_ch, mid_ch, 1, 1, 0),
            _ConvBNReLU(mid_ch, mid_ch, 3, stride, 1))
        self.branch3 = nn.Sequential(
            _ConvBNReLU(in_ch, mid_ch, 1, 1, 0),
            _ConvBNReLU(mid_ch, mid_ch, 3, 1, 1),
            _ConvBNReLU(mid_ch, mid_ch, 3, stride, 1))
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 1, bias=False), nn.Sigmoid())
        self.aggregate = _ConvBNReLU(mid_ch * 3, out_ch, 1, 1, 0)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_ch))
    def forward(self, x):
        identity = x
        gate = self.gate(x)
        b1 = self.branch1(x) * gate
        b2 = self.branch2(x) * gate
        b3 = self.branch3(x) * gate
        out = torch.cat([b1, b2, b3], dim=1)
        out = self.aggregate(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return out + identity

class OSNet(nn.Module):
    def __init__(self, embedding_dim=512, width_mult=1.0):
        super().__init__()
        def c(x): return int(x * width_mult)
        self.conv1 = _ConvBNReLU(3, c(64), 7, 2, 3)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.conv2 = _ConvBNReLU(c(64), c(128), 1, 1, 0)
        self.stage2 = nn.Sequential(_OSBlock(c(128), c(256), stride=2),
                                    _OSBlock(c(256), c(256), stride=1))
        self.stage3 = nn.Sequential(_OSBlock(c(256), c(384), stride=2),
                                    _OSBlock(c(384), c(384), stride=1))
        self.stage4 = nn.Sequential(_OSBlock(c(384), c(512), stride=2),
                                    _OSBlock(c(512), c(512), stride=1))
        self.conv5 = _ConvBNReLU(c(512), c(512), 1, 1, 0)
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self._init_params()
    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None: nn.init.constant_(m.bias, 0)
    def features(self, x):
        x = self.conv1(x); x = self.maxpool(x); x = self.conv2(x)
        x = self.stage2(x); x = self.stage3(x); x = self.stage4(x)
        x = self.conv5(x); x = self.global_avgpool(x)
        x = torch.flatten(x, 1)  # [B, 512]
        return x

class OSNetReID:
    def __init__(self, embedding_dim=OSNET_EMBEDDING_DIM, input_size=OSNET_INPUT_SIZE,
                 weights_path=OSNET_WEIGHTS_PATH, device=DEVICE):
        self.embedding_dim = embedding_dim
        self.input_size = input_size
        self.device = device
        self.model = OSNet(embedding_dim=embedding_dim).to(self.device).eval()
        self._load_weights(weights_path)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    def _load_weights(self, weights_path):
        loaded = False
        if weights_path is not None:
            p = Path(weights_path)
            if p.exists():
                try:
                    state = torch.load(p, map_location=self.device)
                    if isinstance(state, dict) and "state_dict" in state:
                        state = state["state_dict"]
                    state = {k.replace("module.", ""): v for k, v in state.items()}
                    self.model.load_state_dict(state, strict=False)
                    print(f"[ReID] Loaded pretrained OSNet weights from {p}")
                    loaded = True
                except Exception as exc:
                    print(f"[ReID] Failed to load weights from {p}: {exc}")
            else:
                print(f"[ReID] Weights file not found: {p}. Using randomly-initialised OSNet.")
        if not loaded:
            print("[ReID] WARNING: Using randomly-initialised OSNet. "
                  "Provide models/osnet_x1_0_msmt17.pth for better Re-ID accuracy.")
    @torch.no_grad()
    def extract_embedding(self, crop: np.ndarray) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0: return None
        h, w = crop.shape[:2]
        if h < 16 or w < 16: return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.input_size[1], self.input_size[0]),
                         interpolation=cv2.INTER_LINEAR)
        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        feat = self.model.features(tensor)
        feat = F.normalize(feat, p=2, dim=1)
        embedding = feat.cpu().numpy().flatten()
        if np.isnan(embedding).any() or np.linalg.norm(embedding) < 1e-6:
            return None
        return embedding
    @torch.no_grad()
    def extract_embeddings(self, crops: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        return [self.extract_embedding(c) for c in crops]