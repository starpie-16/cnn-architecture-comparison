import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
from models import Baseline_CNN, ResNet, DW
from data_utils import setup_dataloaders
from train_utils import train_and_compare_models, ES, evaluate
# A. CONFIGURATION
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
seed=0
torch.manual_seed(seed)
np.random.seed(seed)
batch_size= 256
ep= 50
lr=1e-3
weight_decay=1e-4
patience = 10
num_classes = 10

# B. DATA
train_loader, test_loader = setup_dataloaders(batch_size=batch_size)

# C. TRAINING
config = {
    'num_epochs': ep,
    'lr': lr,
    'weight_decay': weight_decay,
    'patience': patience,
    'num_classes': num_classes
}

final_results = train_and_compare_models(
    train_loader=train_loader,
    val_loader=test_loader,
    device=device,
    config=config
)
print("\n--- FINAL EXECUTION COMPLETE ---")
