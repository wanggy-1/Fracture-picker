import torch
import torch.nn as nn
import torch.nn.functional as F


class CircularConv2d(nn.Module):
    """Circular padding along width only, zero padding along height."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, dilation=1, bias=True, groups=1):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)
        kz, kw = kernel_size
        dz, dw = dilation
        self.pad_h = (kz // 2) * dz
        self.pad_w = (kw // 2) * dw
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride, padding=0,
            dilation=dilation, bias=bias, groups=groups,
        )

    def forward(self, x):
        if self.pad_w > 0:
            x = F.pad(x, (self.pad_w, self.pad_w, 0, 0), mode="circular")
        if self.pad_h > 0:
            x = F.pad(x, (0, 0, self.pad_h, self.pad_h), mode="constant", value=0.0)
        return self.conv(x)


class ConvReLU(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            CircularConv2d(in_ch, out_ch, 3, bias=True),
            nn.ReLU(inplace=False),
            CircularConv2d(out_ch, out_ch, 3, bias=True),
            nn.ReLU(inplace=False),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvReLU(in_ch, out_ch, dropout=dropout)

    def forward(self, x):
        return self.conv(self.pool(x))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvReLU(out_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class CircularUNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=4, base_ch=32, dropout=0.0):
        super().__init__()
        chs = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]
        self.inc = ConvReLU(in_ch, chs[0], dropout=dropout)
        self.down1 = DownBlock(chs[0], chs[1], dropout=dropout)
        self.down2 = DownBlock(chs[1], chs[2], dropout=dropout)
        self.down3 = DownBlock(chs[2], chs[3], dropout=dropout)
        self.down4 = DownBlock(chs[3], chs[4], dropout=dropout)

        self.up1 = UpBlock(chs[4], chs[3], chs[3], dropout=dropout)
        self.up2 = UpBlock(chs[3], chs[2], chs[2], dropout=dropout)
        self.up3 = UpBlock(chs[2], chs[1], chs[1], dropout=dropout)
        self.up4 = UpBlock(chs[1], chs[0], chs[0], dropout=dropout)
        self.outc = nn.Conv2d(chs[0], num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        y = self.up1(x5, x4)
        y = self.up2(y, x3)
        y = self.up3(y, x2)
        y = self.up4(y, x1)
        return self.outc(y)
