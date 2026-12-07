import torch
import torch.nn as nn

# Split UNet into a DoubleConv block and a UNet class for better modularity and readability.
# DoubleConv idea is taken from VGGNet architecture to expand receptive field from 3x3 to 5x5 with two consecutive 3x3 convolutions.
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels, num_classes, base_filters=32, dropout=0.1):
        super().__init__()

        f = base_filters

        # one pooling layer since pooling has no leanrable parameters, we can use the same pooling layer for all downsampling steps
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (64 -> 32 -> 16 -> 8)
        self.enc1 = DoubleConv(in_channels, f, dropout=dropout)
        self.enc2 = DoubleConv(f, f * 2, dropout=dropout)
        self.enc3 = DoubleConv(f * 2, f * 4, dropout=dropout)
        self.enc4 = DoubleConv(f * 4, f * 8, dropout=dropout)
        # Bottleneck
        self.bottleneck = DoubleConv(f * 8, f * 16, dropout=dropout)

        # Decoder (8 -> 16 -> 32 -> 64)
        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(f * 16, f * 8, dropout=dropout)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(f * 8, f * 4, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(f * 4, f * 2, dropout=dropout)

        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(f * 2, f, dropout=dropout)

        # 1x1 classifier to map the output of the decoder to the desired number of classes (no softmax yet)
        self.head = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1)) # 64 -> 32
        e3 = self.enc3(self.pool(e2)) # 32 -> 16
        e4 = self.enc4(self.pool(e3)) # 16 -> 8

        # Bottleneck
        b = self.bottleneck(self.pool(e4)) # 8 -> 4

        # Decoder
        d4 = self.up4(b) # 4 -> 8
        d4 = torch.cat((d4, e4), dim=1) # skip connection
        d4 = self.dec4(d4)

        d3 = self.up3(d4) # 8 -> 16
        d3 = torch.cat((d3, e3), dim=1) # skip connection
        d3 = self.dec3(d3)

        d2 = self.up2(d3) # 16 -> 32
        d2 = torch.cat((d2, e2), dim=1) # skip connection
        d2 = self.dec2(d2)

        d1 = self.up1(d2) # 32 -> 64
        d1 = torch.cat((d1, e1), dim=1) # skip connection
        d1 = self.dec1(d1)

        # Classifier
        return self.head(d1)

if __name__ == "__main__":
    # Shape and parameter check for both configs
    for (name, in_channels) in [("s2_only", 10), ("multimodal", 16)]:
        model = UNet(in_channels=in_channels, num_classes=5, base_filters=32, dropout=0.1)
        dummy = torch.randn(4, in_channels, 64, 64)  # Batch size of 4, input size of 64x64
        output = model(dummy)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{name:<12} | Input Channels: {tuple(dummy.shape)} | Output Shape: {tuple(output.shape)} | Trainable Parameters: {params:,}")