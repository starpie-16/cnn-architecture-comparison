import torch.nn as nn
import torch.nn.functional as F

class Baseline_CNN (nn.Module):
  def __init__ (self, num_classes=10, p_drop=0.5):
    super().__init__()
    #conv block
    self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
    self.bn1 = nn.BatchNorm2d(32)

    self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
    self.bn2 = nn.BatchNorm2d(64)
    self.pool = nn.MaxPool2d(2, 2) # Halving the spatial dimensions after each call

    self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
    self.bn3 = nn.BatchNorm2d(128)

    #head block
    self.flatten = nn.Flatten()
    self.fc1 = nn.Linear(128*4*4, 256)
    self.relu = nn.ReLU(inplace = True)
    self.dropout = nn.Dropout(p_drop)
    self.fc2 = nn.Linear(256, num_classes) #logit output

    #init weight
    self.__init__weights()
  def __init__weights(self):
    for m in self.modules():
      if isinstance(m, nn.Conv2d):
        #He init for relu
        nn.init.kaiming_normal_(m.weight, nonlinearity ='relu')
        if m.bias is not None:
          nn.init.zeros_(m.bias)

      elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity = 'relu')
        if m.bias is not None:
          nn.init.zeros_(m.bias)

      elif isinstance(m, nn.BatchNorm2d):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

  def forward(self, x):
    x = self.relu(self.bn1(self.conv1(x)))
    x = self.pool(x)
    x = self.relu(self.bn2(self.conv2(x)))
    x = self.pool(x)
    x = self.relu(self.bn3(self.conv3(x)))
    x = self.pool(x)
    x = self.flatten(x)
    x = self.relu(self.fc1(x))
    x = self.dropout(x)
    logits = self.fc2(x)
    return logits
  

class BasicBlock(nn.Module): #for resnet
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = downsample  # match dims when stride!=1 or channels change

    def forward(self, x):
        identity = x
        out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
        out = self.conv2(out); out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNet(nn.Module):
  def __init__(self, num_classes=10):
    super().__init__()
    self.stem=nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True)
    )
    # 3 residual stages
    self.layer1 = self._make_layer(32, 32, blocks=2, stride=1)
    self.layer2 = self._make_layer(32, 64, blocks=2, stride=2)
    self.layer3 = self._make_layer(64, 128, blocks=2, stride=2)
    self.avgpool = nn.AdaptiveAvgPool2d((1,1))
    self.fc = nn.Linear(128, num_classes)

  def _make_layer(self, in_ch, out_ch, blocks, stride):
    downsample = None
    if stride != 1 or in_ch != out_ch:
      downsample = nn.Sequential(
          nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
          nn.BatchNorm2d(out_ch)
      )
    layers = [BasicBlock(in_ch, out_ch, stride=stride, downsample=downsample)]
    for _ in range(1, blocks):
      layers.append(BasicBlock(out_ch, out_ch))
    return nn.Sequential(*layers)

  def forward(self, x):
    x = self.stem(x)
    x = self.layer1(x)
    x = self.layer2(x)
    x = self.layer3(x)
    x = self.avgpool(x)
    x = torch.flatten(x, 1)
    return self.fc(x)
  

class DWSeparableConvBlock(nn.Module): #cho DW
  def __init__ (self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False ):
    super().__init__()
    self.depthwise = nn.Conv2d(
        in_ch,
        in_ch,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        groups=in_ch,
        bias=bias
    )
    self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
    self.bn = nn.BatchNorm2d(out_ch)
    self.act = nn.ReLU(inplace=True)

  def forward(self, x):
    x =  self.depthwise(x)
    x = self.pointwise(x)
    x = self.bn(x)
    return self.act(x)
  

class DW(nn.Module):
  def __init__(self, num_classes=10):
    super().__init__()
    self.features = nn.Sequential(
    DWSeparableConvBlock(3, 32, stride=1),
    DWSeparableConvBlock(32, 64, stride=2),
    DWSeparableConvBlock(64, 64, stride=1),
    DWSeparableConvBlock(64, 128, stride=2),
  )


    self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) # reduce to 1x1
    self.fc = nn.Linear(128, num_classes) # final amount of channels is 128

  def forward(self, x):
    x = self.features(x)
    x = self.avgpool(x)
    x = torch.flatten(x, 1) # equivalent to view(x.size(0), -1)
    return self.fc(x)

