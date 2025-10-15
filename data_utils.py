import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010) #standard CIFAR stats

train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# DATASET
def setup_dataloaders(batch_size, num_workers=2): 

    train_data = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_tf)
    test_data = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_tf)
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, test_loader