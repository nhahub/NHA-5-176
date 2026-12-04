"""Three seven-class model factories (torchvision pretrained weights downloaded on first use)."""
from torch import nn
from torchvision import models
from .constants import CLASSES

class BaselineCNN(nn.Module):
    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        blocks=[]; input_channels=3
        for channels in (32,64,128,256):
            blocks.extend([nn.Conv2d(input_channels,channels,3,padding=1),nn.BatchNorm2d(channels),
                           nn.ReLU(inplace=True),nn.MaxPool2d(2)])
            input_channels=channels
        self.features=nn.Sequential(*blocks)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(.35),nn.Linear(256,n_classes))
    def forward(self,x): return self.classifier(self.pool(self.features(x)))

def build_model(name,pretrained=True,n_classes=len(CLASSES)):
    if name=='baseline': return BaselineCNN(n_classes)
    if name=='resnet50':
        weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        model=models.resnet50(weights=weights)
        model.fc=nn.Linear(model.fc.in_features,n_classes)
        return model
    if name=='efficientnet_b0':
        weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model=models.efficientnet_b0(weights=weights)
        model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,n_classes)
        return model
    raise ValueError(f'Unknown model: {name}')

def get_gradcam_layer(model,name):
    if name=='baseline': return model.features[12] # final Conv2d
    if name=='resnet50': return model.layer4[-1].conv3
    if name=='efficientnet_b0': return model.features[-1]
    raise ValueError(name)
