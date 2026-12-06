import math, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os

dev = "cuda" if torch.cuda.is_available() else "cpu"

H = W = 30
N_BURN = 3000      # pasi simulati pana cand traiectoria a intrat in ciclu (tranzientul maxim din date: ~4200, p99: ~1400)
N_FEAT = 8         # cati pasi dupa burn-in sunt comparati cu starea de referinta
MAX_SAMPLES = None # pune ex. 1000 pentru un test rapid local (simularea e partea costisitoare)


def true_step(x):
    # regula exacta Game of Life pe tor, folosita DOAR ca sa genereze tintele pentru invatarea regulii
    x = x[:, None]
    kernel = torch.ones(1, 1, 3, 3, device=x.device)
    kernel[0, 0, 1, 1] = 0
    neighbours = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), kernel)
    return (((neighbours == 3) | ((x == 1) & (neighbours == 2)))[:, 0]).float()


class CustomDataSet(Dataset):
    # setul pentru cap: intrari = distantele de revenire (features), tinte = 0/1 (one-hot)
    def __init__(self, X, targets=None, num_clases=2):
        self.inputs = torch.tensor(X, dtype=torch.float32, device=dev)
        self.targets = torch.tensor(CustomDataSet._one_hot_encoding(targets,num_clases), dtype=torch.float32, device=dev) if targets is not None else None

    def _one_hot_encoding(targets,num_clases):
        targets_one_hot = np.zeros((targets.size,num_clases))
        targets_one_hot[np.arange(targets.size), targets] = 1
        return targets_one_hot

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        x = self.inputs[index]
        if self.targets is not None:
            return x, self.targets[index]
        return x


class RuleDataSet(Dataset):
    # perechi (stare, starea urmatoare) pe grile aleatoare cu densitati diferite (inlocuieste augmentarea)
    def __init__(self, n):
        density = torch.empty(n, 1, 1).uniform_(0.02, 0.7)
        states = (torch.rand(n, H, W) < density).float()
        next_states = true_step(states)
        self.inputs = states.to(dev)
        self.targets = F.one_hot(next_states.long(), 2).permute(0, 3, 1, 2).float().to(dev)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


class ChannelLayerNorm(nn.Module):
    # LayerNorm pe canale, separat pentru fiecare celula (varianta de LayerNorm pentru convolutii)
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class RuleNet(nn.Module):
    # invata regula locala: vecinatatea 3x3 (tor) -> starea urmatoare a celulei (2 clase)
    def __init__(self, channels=16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, padding_mode="circular"),
            ChannelLayerNorm(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
            ChannelLayerNorm(channels),
            nn.SiLU(),
            nn.Conv2d(channels, 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for layer in self.network:
            if isinstance(layer, nn.Conv2d):
                lim = math.sqrt(6 / layer.weight[0].numel())
                nn.init.uniform_(layer.weight, -lim, lim)
                nn.init.zeros_(layer.bias)

    def forward(self, input):
        return self.network(input[:, None])

    def get_optimizer_params(self,weight_decay=1e-4):
        decay_params = []
        no_decay_params = []

        for _, param in self.network.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0}
        ]


class HeadNet(nn.Module):
    # citeste cat de departe e starea de ea insasi dupa 1..N_FEAT pasi (0 = a revenit exact) -> oscilator sau nu
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(N_FEAT, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 2),
        )
        self._init_weights()

    def _init_weights(self):
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                lim = math.sqrt(6 / layer.in_features)
                nn.init.uniform_(layer.weight, -lim, lim)
                nn.init.zeros_(layer.bias)

    def forward(self,input):
        return self.network(input)

    def get_optimizer_params(self,weight_decay=1e-4):
        decay_params = []
        no_decay_params = []

        for _, param in self.network.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0}
        ]


class CustomModel(nn.Module):
    # modelul final: stare initiala (B,30,30) -> logiti (B,2); logit 1 = intra intr-un oscilator (y=1)
    def __init__(self):
        super().__init__()
        self.rule = RuleNet()
        self.head = HeadNet()

    @torch.no_grad()
    def step(self, x):
        return self.rule(x).argmax(dim=1).float()

    @torch.no_grad()
    def features(self, x):
        for _ in range(N_BURN):
            x = self.step(x)
        reference = x
        distances = []
        for _ in range(N_FEAT):
            x = self.step(x)
            distances.append((x != reference).flatten(1).sum(1).float())
        return torch.log1p(torch.stack(distances, dim=1)) / math.log1p(H * W)

    def forward(self, input):
        return self.head(self.features(input))

    @torch.no_grad()
    def check_rule(self):
        # verificare exhaustiva: toate cele 512 vecinatati 3x3 trebuie sa produca starea corecta
        idx = torch.arange(512, device=dev)
        patches = ((idx[:, None] >> torch.arange(9, device=dev)) & 1).float().view(512, 3, 3)
        logits = self.rule(patches)[:, :, 1, 1]
        target = true_step(patches)[:, 1, 1].long()
        correct = (logits.argmax(dim=1) == target).sum().item()
        margin = (logits[:, 1] - logits[:, 0]).abs().min().item()
        print(f"Regula invatata: {correct}/512 vecinatati corecte | margine minima logiti: {margin:.3f}")
        return correct == 512


class Trainer:
    def __init__(self,model,optimizer,criterion,dataloader_train,dataloader_validation,
                 max_learning_rate=0.05,min_learning_rate=0.001,time_limit_seconds=5.0*60,target_accuracy=100.0):
        self.model=model
        self.optimizer=optimizer
        self.criterion=criterion
        self.dataloader_train=dataloader_train
        self.dataloader_validation=dataloader_validation
        self.max_learning_rate=max_learning_rate
        self.min_learning_rate=min_learning_rate
        self.time_limit_seconds=time_limit_seconds
        self.target_accuracy=target_accuracy

    def _validate_epoce(self):
        self.model.eval()
        epoce_error = 0.0
        total_val = 0
        total_elements = 0
        val_correct = 0
        predicted_outputs=[]

        with torch.no_grad():
            for batch_X, batch_targets in self.dataloader_validation:
                outputs = self.model(batch_X)
                error = self.criterion(outputs, batch_targets)
                epoce_error += error.item() * batch_X.size(0)

                predicted = torch.argmax(outputs, dim=1)
                target_idx = torch.argmax(batch_targets, dim=1)

                predicted_outputs+=predicted.flatten().tolist()
                total_val += batch_targets.size(0)
                total_elements += target_idx.numel()
                val_correct += (predicted == target_idx).sum().item()

        epoce_error = epoce_error / total_val
        epoce_accuracy = (val_correct / total_elements) * 100
        return epoce_error, epoce_accuracy, predicted_outputs

    def _copy_model_weights(model):
        saved_state={name_layer: tensor.clone().detach().cpu() for name_layer, tensor in model.state_dict().items()}
        return saved_state

    def train(self):
        max_learning_rate = self.max_learning_rate
        min_learning_rate = self.min_learning_rate
        max_epoces = 300

        cycle_length = 5
        next_cycle_mult = 2
        cur_epoce_cycle = 0

        best_val_error = float('inf')
        best_accuracy = 0.0
        best_model_weights=Trainer._copy_model_weights(self.model)

        start_time = time.time()
        time_limit_seconds = self.time_limit_seconds

        for i in range(1,max_epoces):
            self.model.train()

            learning_rate=min_learning_rate + 0.5*(max_learning_rate-min_learning_rate)*(1+math.cos(math.pi*cur_epoce_cycle/cycle_length))
            for opt_params_layer in self.optimizer.param_groups:
                opt_params_layer["lr"]=learning_rate

            for batch_X, batch_targets in self.dataloader_train:
                self.optimizer.zero_grad()
                outputs=self.model(batch_X)
                error=self.criterion(outputs,batch_targets)
                error.backward()
                self.optimizer.step()

            epoce_error, epoce_accuracy, _ = self._validate_epoce()
            print(f"Epoce {i} | LR: {learning_rate:.5f} | Error: {epoce_error:.4f} | Acc: {epoce_accuracy:.4f} | Cycle: {cur_epoce_cycle+1}/{cycle_length}")

            if epoce_accuracy > best_accuracy:
                best_val_error = epoce_error
                best_accuracy = epoce_accuracy
                best_model_weights = Trainer._copy_model_weights(self.model)

            if best_accuracy >= self.target_accuracy:
                print(f"\n>>> TARGET: Best Error: {best_val_error:.4f} | Best Accuracy: {best_accuracy:.4f}<<<")
                break

            cur_epoce_cycle+=1
            if cur_epoce_cycle >= cycle_length:
                cur_epoce_cycle = 0
                cycle_length *= next_cycle_mult

            elapsed_time = time.time() - start_time
            if elapsed_time >= time_limit_seconds:
                print(f"\n>>> TIMEOUT: Best Error: {best_val_error:.4f} | Best Accuracy: {best_accuracy:.4f}<<<")
                break

        return best_model_weights


def compute_features(model, X, batch_size=1024):
    model.eval()
    features = []
    start_time = time.time()
    for i in range(0, len(X), batch_size):
        batch_X = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=dev)
        features.append(model.features(batch_X).cpu())
        print(f"  features {min(i + batch_size, len(X))}/{len(X)} | {time.time() - start_time:.0f}s")
    return torch.cat(features).numpy()


def split_by_group(group_id, fractions=(0.8, 0.1, 0.1), seed=0):
    # familiile (stare de baza + perturbarile ei) nu se rup intre train / val / test
    groups = np.unique(group_id)
    groups = groups[np.random.RandomState(seed).permutation(len(groups))]
    a = int(fractions[0] * len(groups))
    b = int((fractions[0] + fractions[1]) * len(groups))
    which = np.zeros(len(group_id), dtype=int)
    which[np.isin(group_id, groups[a:b])] = 1
    which[np.isin(group_id, groups[b:])] = 2
    return [np.where(which == k)[0] for k in range(3)]


def main():
    path = "life_full/"
    path = "/kaggle/input/datasets/caraboy2005/life-full/"

    X = np.load(path + "X.npy")
    targets = np.load(path + "y.npy")
    group_id = np.load(path + "group_id.npy")

    idx_train, idx_validation, idx_test = split_by_group(group_id)
    if MAX_SAMPLES is not None:
        idx_train, idx_validation, idx_test = idx_train[:MAX_SAMPLES], idx_validation[:MAX_SAMPLES // 5], idx_test[:MAX_SAMPLES // 5]

    model=CustomModel().to(dev)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # ETAPA 1: reteaua invata regula Game of Life (datele se genereaza singure, nu e nevoie de setul colegilor)
    dataloader_rule_train = DataLoader(RuleDataSet(20000),batch_size=128,shuffle=True)
    dataloader_rule_validation = DataLoader(RuleDataSet(2000),batch_size=128,shuffle=False)

    # aici SGD ramane blocat pe platoul "toate celulele moarte" (78.9%), asa ca regula se invata cu AdamW
    opt=torch.optim.AdamW(model.rule.get_optimizer_params(),lr=3e-3)
    best_rule_weights=Trainer(model.rule,opt,criterion,dataloader_rule_train,dataloader_rule_validation,
                              max_learning_rate=3e-3,min_learning_rate=1e-4,
                              time_limit_seconds=5.0*60,target_accuracy=100.0).train()
    model.rule.load_state_dict(best_rule_weights)
    if not model.check_rule():
        print("ATENTIE: regula nu e exacta, mai antreneaza etapa 1 (creste time_limit_seconds)")
    for param in model.rule.parameters():
        param.requires_grad = False

    # ETAPA 2: simulare (fara gradient) -> distantele de revenire; se calculeaza o singura data
    features_train = compute_features(model, X[idx_train])
    features_validation = compute_features(model, X[idx_validation])
    features_test = compute_features(model, X[idx_test])

    dataloader_train = DataLoader(CustomDataSet(features_train,targets[idx_train]),batch_size=128,shuffle=True)
    dataloader_validation = DataLoader(CustomDataSet(features_validation,targets[idx_validation]),batch_size=128,shuffle=False)
    dataloader_test = DataLoader(CustomDataSet(features_test,targets[idx_test]),batch_size=128,shuffle=False)

    # capul de la Life e foarte mic (8 intrari) si SGD ramane blocat la nivel de sansa, asa ca si aici se foloseste AdamW
    opt=torch.optim.AdamW(model.head.get_optimizer_params(),lr=3e-3)
    best_head_weights=Trainer(model.head,opt,criterion,dataloader_train,dataloader_validation,
                              max_learning_rate=3e-3,min_learning_rate=1e-4,
                              time_limit_seconds=1.0*60,target_accuracy=100.0).train()
    model.head.load_state_dict(best_head_weights)

    test_error, test_accuracy, _ = Trainer(model.head,opt,criterion,dataloader_train,dataloader_test)._validate_epoce()
    print(f"\nTEST | Error: {test_error:.4f} | Acc: {test_accuracy:.4f}")

    torch.save(model.state_dict(), "life_weights.pt")


if __name__=="__main__":
    main()