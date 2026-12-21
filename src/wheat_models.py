
import torch, torch.nn as nn, torch.nn.functional as F
import timm, segmentation_models_pytorch as smp

class DinoSeg(nn.Module):
    def __init__(self, backbone='vit_small_patch14_dinov2.lvd142m', pretrained=True, n_layers=4):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, dynamic_img_size=True, num_classes=0)
        self.n_layers, c = n_layers, self.backbone.embed_dim
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.reduce = nn.Sequential(nn.Conv2d(c * n_layers, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.up1, self.up2 = block(256, 128), block(128, 64)
        self.head = nn.Conv2d(64, 1, 1)
    def forward(self, x):
        H, W = x.shape[-2:]
        h14, w14 = (H // 14) * 14, (W // 14) * 14
        z = F.interpolate(x, size=(h14, w14), mode='bilinear', align_corners=False)
        feats = self.backbone.forward_intermediates(z, indices=self.n_layers, output_fmt='NCHW', intermediates_only=True)
        y = self.reduce(torch.cat(feats, 1))
        y = self.up1(F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False))
        y = self.up2(F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False))
        return F.interpolate(self.head(y), size=(H, W), mode='bilinear', align_corners=False)

def build_model(name, pretrained=True):
    arch, enc = name.split('__', 1)
    if arch == 'dinov2':
        return DinoSeg(enc, pretrained=pretrained)
    return smp.create_model(arch, encoder_name=enc, encoder_weights='imagenet' if pretrained else None, in_channels=3, classes=1)

def param_groups(model, lr, backbone_factor):
    if isinstance(model, DinoSeg):
        bb = list(model.backbone.parameters()); ids = {id(p) for p in bb}
        return [{'params': bb, 'lr': lr * backbone_factor}, {'params': [p for p in model.parameters() if id(p) not in ids], 'lr': lr}]
    return [{'params': model.parameters(), 'lr': lr}]
