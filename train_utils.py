import torch
import torch.nn as nn
import numopy as np
from sklearn.metrics import f1_score, accuracy_score
import time
import copy

# Early stopping class
class ES:
  def __init__ (self, patience=12, min_delta=1e-4, mode='min', restore_best=True):
    assert mode in ('min', 'max')
    self.patience = patience
    self.min_delta = min_delta
    self.mode = mode
    self.restore_best = restore_best
    self.best_score = None
    self.best_state = None
    self.num_bad_ep = 0
    self.is_stop = False

  def step(self, current, model):
    #current: scalar metric (val_loss or val_acc)
    score = current if self.mode =='max' else -current
    if self.best_score is None:
      self.best_score = score
      if self.restore_best:
        self.best_state = copy.deepcopy(model.state_dict()) #save best model

    if score > self.best_score + self.min_delta:
      self.best_score = score
      self.num_bad_ep = 0
      if self.restore_best:
        self.best_state = copy.deepcopy(model.state_dict())
      return False #keep training
    else:
      self.num_bad_ep +=1
      if self.num_bad_ep > self.patience:
        self.is_stop = True
        if self.restore_best and self.best_state is not None:
          model.load_state_dict(self.best_state)
        return True #stop training
      return False

# Evaluation function
def evaluate(model, loader):
  model.eval()
  total, correct =0,0
  running_loss = 0.0
  all_preds, all_labels = [], []
  with torch.no_grad():
    for xb, yb in loader:
      xb, yb = xb.to(device), yb.to(device)
      logits = model(xb)
      loss = criterion(logits, yb)
      running_loss += loss.item()*xb.size(0)
      preds = logits.argmax(dim=1)
      all_preds.extend(preds.cpu().numpy())
      all_labels.extend(yb.cpu().numpy())

  total = len(all_labels)
  avg_loss = running_loss / total
  correct = (np.array(all_preds) == np.array(all_labels)).sum()
  top1_accuracy = correct / total

  precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
  recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
  f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
  conf_matrix = confusion_matrix(all_labels, all_preds)
  return avg_loss, top1_accuracy, precision, recall, f1, conf_matrix

# Training loop
def train_and_compare_models(train_loader, val_loader, device, config):
    model_dict = {
        "BASELINE_CNN": Baseline_CNN(num_classes=10).to(device),
        "RESNET_MODEL": ResNet(num_classes=10).to(device),
        "DW_CNN": DW(num_classes=10).to(device)
    }
    
    RESULTS = {}
    
    
    lr = config['lr']
    weight_decay = config['weight_decay']
    ep = config['num_epochs']
    patience = config['patience']
    
    for model_name, model in model_dict.items():
        print(f"\n--- START TRAINING: {model_name} ---")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        early_stopping = ES(patience=patience, min_delta=1e-4, mode='min', restore_best=True) 

        for epoch in range(1, ep + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_idx, (xb, yb) in enumerate(train_loader):
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()

                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0) 
                optimizer.step()

                running_loss += loss.item() * xb.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += xb.size(0)

            train_loss = running_loss / total
            train_acc = correct / total
            
            val_loss, val_acc, *metrics = evaluate(model, val_loader, device)
            scheduler.step()

            if early_stopping.step(val_loss, model):
                print(f"STOP {model_name} AT {epoch} EPOCH.")
                print(f"Epoch {epoch}/{ep} | train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | val_loss={val_loss:.4f}, val_acc={val_acc:.4f} | time={time.time()-t0:.1f}s")
                break 

            print(f"Epoch {epoch}/{ep} | train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | val_loss={val_loss:.4f}, val_acc={val_acc:.4f} | time={time.time()-t0:.1f}s")

        final_loss, final_acc, final_prec, final_rec, final_f1, _ = evaluate(model, val_loader, device)
        
        RESULTS[model_name] = {
            "Accuracy": final_acc,
            "F1-score": final_f1,
            "Loss": final_loss
        }
        print(f"--- FINAL RESULT {model_name}: Acc={final_acc:.4f}, F1={final_f1:.4f} ---")

    print("\n\n--- CONCLUSION: MODEL COMPARISON SUMMARY ---")
    for name, res in RESULTS.items():
        print(f"[{name}] Acc: {res['Accuracy']:.4f}, F1: {res['F1-score']:.4f}")
        
    return RESULTS