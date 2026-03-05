import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """
    ResNet "BasicBlock" used in ResNet18/ResNet34.

    Key idea: skip connection (identity / shortcut).
    Instead of learning H(x), the block learns F(x) and outputs:
        y = x + F(x)

    This helps:
    - gradients flow better (less vanishing gradients)
    - earlier information is preserved (your instructor's point)
    - deeper networks train more reliably
    """
    expansion = 1  # for BasicBlock, output channels don't get expanded

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # Main path: Conv -> BN -> ReLU -> Conv -> BN
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut path:
        # If input shape != output shape (channels or spatial size),
        # we use a 1x1 conv to match dimensions.
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # Main path
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # Add skip connection (preserve info + easier optimization) 
        out = out + self.shortcut(x)
        #relu la nnaddif
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """
    CIFAR-style ResNet.

    Differences from ImageNet ResNet:
    - First conv is 3x3 stride 1 (not 7x7 stride 2)
    - No maxpool at the beginning
    Because CIFAR-10 images are only 32x32.
    """

    def __init__(self, block, layers, num_classes=10):
        super().__init__()
        self.in_channels = 64

        # "Stem" for CIFAR: 3x3 conv, stride 1
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)

        # ResNet stages:
        # Each stage has multiple residual blocks.
        # Stride=2 downsamples spatial resolution (32->16->8->4)
        self.layer1 = self._make_layer(block, 64,  layers[0], stride=1)  # 32x32
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)  # 16x16
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)  # 8x8
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)  # 4x4

        # Global average pooling reduces HxW to 1x1 by averaging.
        # Then a Linear layer maps features -> classes.
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Good default init for conv nets
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu") 
                # (Kaiming for Conv layers, identity initialization for BatchNorm).
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                # Apply good default weight initialization for conv networks
                nn.init.constant_(m.bias, 0.0)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """
        Builds one ResNet stage by stacking multiple residual blocks.
        The first block may downsample (stride=2) and change channels,
        while the remaining blocks keep the same shape.
        """
        
        strides = [stride] + [1] * (num_blocks - 1)
        blocks = []
        for s in strides:
            blocks.append(block(self.in_channels, out_channels, stride=s))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*blocks)

    def forward(self, x):
        # Stem
        out = F.relu(self.bn1(self.conv1(x)))

        '''
        byekhoud 3 in channels w bi talli3 64 baaden l bn byaamel normalize la hal 64
        relu byaamil l negative values 0
        baaden baado ykhlae layer1
        '''
        # Residual stages
        out = self.layer1(out)
        '''
        layer1 ma ela downsample laenno stride 1.
        rah tkhlae 2 basic blocks (layers[0] = 2)
        aandoun 64 in w out channels (check params line 102 and 84) 
        '''
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Head: global average pool + linear classifier
        out = self.avg_pool(out)             # byaatine [B, 512, 1, 1] avg of each 4 into 1
        out = torch.flatten(out, 1)          # makes into 1D [B, 512]
        out = self.fc(out)                   # 10 outputs only [B, 10]
        return out


def build_model(num_classes=10):
    # Keeps train.py clean and lets us swap architectures easily.
    # ResNet18 = 2 blocks per stage
    return ResNet(BasicBlock, layers=[2, 2, 2, 2], num_classes=num_classes)