import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --- EDSR ARCHITECTURE ---
class ResidualBlock(nn.Module):
    def __init__(self, channels, res_scale=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.conv1(x)
        res = F.relu(res)
        res = self.conv2(res)
        return x + res * self.res_scale

class AdvancedEDSR(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=64, num_res_blocks=16):
        super().__init__()
        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(features) for _ in range(num_res_blocks)])
        self.tail = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(features, features * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True)
        )
        self.reconstruction = nn.Conv2d(features, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x1 = self.head(x)
        res = self.body(x1)
        res = self.tail(res)
        x1 = x1 + res
        x_up = self.upsample(x1)
        out = self.reconstruction(x_up)
        return out

# --- NAFNet ARCHITECTURE ---
class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
    def forward(self, x):
        return self.norm(x)

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class SCA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(c, c, 1)
    def forward(self, x):
        return x * self.conv(self.pool(x))

class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, c*2, 1)
        self.conv2 = nn.Conv2d(c*2, c*2, 3, 1, 1, groups=c*2)
        self.sg = SimpleGate()
        self.sca = SCA(c)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.norm2 = LayerNorm2d(c)
        self.ffn_conv1 = nn.Conv2d(c, c*2, 1)
        self.ffn_sg = SimpleGate()
        self.ffn_conv2 = nn.Conv2d(c, c, 1)
        self.beta = 0.2
        self.gamma = 0.2

    def forward(self, x):
        res = self.norm1(x)
        res = self.conv1(res)
        res = self.conv2(res)
        res = self.sg(res)
        res = self.sca(res)
        res = self.conv3(res)
        x = x + res * self.beta
        res = self.norm2(x)
        res = self.ffn_conv1(res)
        res = self.ffn_sg(res)
        res = self.ffn_conv2(res)
        return x + res * self.gamma

class NAFNet(nn.Module):
    def __init__(self, in_c=1, out_c=1, width=64, enc_blks=[2, 2, 4, 8], dec_blks=[2, 2, 2, 2]):
        super().__init__()
        self.intro = nn.Conv2d(in_c, width, 3, 1, 1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for num_blks in enc_blks:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num_blks)]))
            self.downs.append(nn.Conv2d(chan, chan*2, 2, 2))
            chan *= 2
        self.middle = nn.Sequential(*[NAFBlock(chan) for _ in range(4)])
        self.up_blocks = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for num_blks in dec_blks:
            self.up_blocks.append(nn.Sequential(nn.Conv2d(chan, chan*2, 1), nn.PixelShuffle(2)))
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num_blks)]))
        self.ending = nn.Sequential(nn.Conv2d(width, width * 4, 3, 1, 1), nn.PixelShuffle(2), nn.Conv2d(width, out_c, 3, 1, 1))
        
    def forward(self, x):
        x_intro = self.intro(x)
        enc_outs = []
        out = x_intro
        for enc, down in zip(self.encoders, self.downs):
            out = enc(out)
            enc_outs.append(out)
            out = down(out)
        out = self.middle(out)
        for up, dec, enc_out in zip(self.up_blocks, self.decoders, reversed(enc_outs)):
            out = up(out)
            out = out + enc_out
            out = dec(out)
        res = self.ending(out)
        x_up = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return res + x_up


# --- TTA and Main Inference ---

def load_weights(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model

def tta_forward(model, tensor_img):
    outputs = []
    for flip in [False, True]:
        x = torch.flip(tensor_img, [3]) if flip else tensor_img
        for rot in [0, 1, 2, 3]:
            x_rot = torch.rot90(x, rot, [2, 3])
            with torch.no_grad():
                out_rot = model(x_rot)
            out = torch.rot90(out_rot, -rot, [2, 3])
            out = torch.flip(out, [3]) if flip else out
            outputs.append(out)
    return torch.mean(torch.stack(outputs), dim=0)

def main():
    if len(sys.argv) != 3:
        print("Usage: python run.py <input_dir> <output_dir>")
        sys.exit(1)
        
    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on {device}...")
    
    # Load Models
    script_dir = Path(__file__).parent
    edsr = AdvancedEDSR()
    edsr = load_weights(edsr, script_dir / "models" / "lightweight_sr_v2.pth", device)
    
    nafnet = NAFNet(width=64)
    nafnet = load_weights(nafnet, script_dir / "models" / "nafnet_final.pth", device)
    
    # Process Files
    files = list(input_dir.rglob("*.npy"))
    # Exclude macOS metadata files
    files = [f for f in files if "__MACOSX" not in str(f) and not f.name.startswith("._")]
    
    for f in tqdm(files, desc="Restoring Images"):
        noisy_np = np.load(f, allow_pickle=True).astype(np.float32)
        tensor_img = torch.from_numpy(noisy_np).unsqueeze(0).unsqueeze(0).to(device)
        
        out1 = tta_forward(edsr, tensor_img)
        out2 = tta_forward(nafnet, tensor_img)
        
        # 80/20 Ensemble
        final_out = (out1 * 0.80) + (out2 * 0.20)
        
        restored_np = final_out.squeeze().cpu().numpy()
        
        # Clip to [0, 1] and handle NaN/Inf
        restored_np = np.nan_to_num(restored_np, nan=0.0, posinf=1.0, neginf=0.0)
        restored_np = np.clip(restored_np, 0.0, 1.0)
        
        np.save(output_dir / f.name, restored_np)

if __name__ == "__main__":
    main()
