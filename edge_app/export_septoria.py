"""Exports the septoria classifier (DINOv2 ViT-S/14, 3 classes, 392 x 392) to ONNX. Run as a separate process (the DINOv2 export can hang
inside a notebook). Usage: python export_septoria.py <best.pt> <out.onnx>"""
import sys, torch, timm
ckpt, out = sys.argv[1:3]
m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False, num_classes=3, img_size=392)
m.load_state_dict(torch.load(ckpt, map_location='cpu')); m.eval()
x = torch.randn(1, 3, 392, 392)
for kw in [dict(dynamo=False, opset_version=17), dict(dynamo=True, opset_version=18)]:
    try:
        torch.onnx.export(m, (x,), out, input_names=['x'], output_names=['y'], **kw); print('exported with', kw); break
    except Exception as e:
        print('export failed with', kw, type(e).__name__, str(e)[:200])
