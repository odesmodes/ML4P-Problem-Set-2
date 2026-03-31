'''
ML4P HW 2 Problem 2 Part 3 (Experiments) 
Author: Sarah Odeh (NYU)

See 'my understanding of the workflow (ps2)' for extra documentation
'''

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from the_well.data import WellDataset
import numpy as np
import matplotlib.pyplot as plt

# Reproducibility
SEED = 17
torch.manual_seed(SEED)
np.random.seed(SEED)

# Check for cuda availability
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# LOADING THE DATA
def get_dataloaders(batch_size=32, data_path="./data",subset_sizes={"train": 50, "valid": 10,"test":15}):

    def load_split(split_name, shuffle): #split_name: train, valid, test
        dataset = WellDataset(
            well_base_path=data_path,
            well_dataset_name="gray_scott_reaction_diffusion",
            well_split_name=split_name,
            n_steps_input=1,
            n_steps_output=1,
            use_normalization=True,
        )
        
        # Take subset of the data
        n = subset_sizes.get(split_name)
        if n is not None:
            n = min(n, len(dataset))
            dataset, _ = torch.utils.data.random_split(
                dataset, [n, len(dataset) - n],
                generator=torch.Generator().manual_seed(SEED)
            )
        
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)
        
        return loader, len(dataset)

    train_loader, n_train = load_split("train", shuffle=True)
    val_loader,   n_val   = load_split("valid", shuffle=False)
    test_loader,  n_test  = load_split("test",  shuffle=False)

    print(f"Train: {n_train} | Val: {n_val} | Test: {n_test}")
    return train_loader, val_loader, test_loader

# Reshape the data sets to match torch expectations
def get_batch(batch, device):
    x = batch['input_fields'].squeeze(1).permute(0, 3, 1, 2).float().to(device)
    y = batch['output_fields'].squeeze(1).permute(0, 3, 1, 2).float().to(device)
    return x, y

# Save the loaders
train_loader, val_loader, test_loader = get_dataloaders()
    
# BUILDING THE MODELS

# Making a convolutional block 
class ConvBlock(nn.Module):
    
    #padding_mode controls whether the model is equivariant ('circular') or not ('zeros'). Circular by default.
    def __init__(self, in_ch, out_ch, kernel_size=3, padding_mode='circular'):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size,
                      padding=kernel_size // 2, padding_mode=padding_mode,
                      bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

# Define the CNN
class diffusionCNN(nn.Module):
    
    def __init__(self, in_ch=2, out_ch=2, hidden=64, padding_mode='circular'):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_ch, hidden, padding_mode=padding_mode),
            ConvBlock(hidden, hidden, padding_mode=padding_mode),
            ConvBlock(hidden, hidden, padding_mode=padding_mode),
            nn.Conv2d(hidden, out_ch, kernel_size=1),
        )
    
    def forward(self, x):
        return self.net(x)

# Define the models

equivariant_model = diffusionCNN(padding_mode='circular').to(DEVICE)
baseline_model = diffusionCNN(padding_mode='zeros').to(DEVICE)

# Unit tests to make sure that equivariance works

def check_equivariance(model, name, in_ch=2, H=128, W=128):

    model.eval()
    errors = []
    n_trials = 20
    threshold = 1e-5    

    with torch.no_grad():
        for _ in range(n_trials):

            x = torch.randn(1, in_ch, H, W).to(next(model.parameters()).device)
            y = model(x)

            shift = torch.randint(0, H, (2,)).tolist()
            x_shifted = torch.roll(x, shifts=shift, dims=(2, 3))
            
            y_xshifted = model(x_shifted)
            y_yshifted = torch.roll(y, shifts=shift, dims=(2, 3))

            err = (y_xshifted - y_yshifted).abs().max().item()
            errors.append(err)

    max_err  = max(errors)
    status   = "is equivariant" if max_err < threshold else "is not equivariant"

    print(f" {name} {status} with max_err={max_err:.2e} (threshold={threshold:.2e})")
    
    return max_err

#check_equivariance(equivariant_model, 'Equivariant CNN')
#check_equivariance(baseline_model, 'Baseline CNN')

# TRAINING AND VALIDATION

# Train (one epoch)
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    epoch_loss = 0
    
    for batch in loader:
        x, y = get_batch(batch, device)
        
        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) #gradient clipping
        optimizer.step()
        
        epoch_loss += loss.item()

    return epoch_loss / len(loader) #return avg loss per epoch

# Validate
@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    epoch_loss = 0

    for batch in loader:
        x, y = get_batch(batch, device)
        pred = model(x)
        loss = loss_fn(pred, y)
        epoch_loss += loss.item()

    return epoch_loss / len(loader)

# Full training loop
def train_model(model, train_loader, val_loader, n_epochs=100, lr=1e-3, device=DEVICE):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    loss_fn = nn.MSELoss()

    train_losses = []
    val_losses = []

    for epoch in range(n_epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss   = evaluate(model, val_loader, loss_fn, device)
        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
    return model,train_losses, val_losses

# Save model, train_losses, and validation losses
e_model, e_train_losses, e_val_losses = train_model(equivariant_model, train_loader, val_loader)
b_model, b_train_losses, b_val_losses = train_model(baseline_model, train_loader, val_loader)

# Plot the loss curves
plt.plot(e_val_losses, label='Equivariant Val Loss')
plt.plot(b_val_losses, label='Baseline Val Loss')
plt.plot(e_train_losses, label='Equivariant Train Loss')
plt.plot(b_train_losses, label='Baseline Train Loss')
plt.xlabel('number of epochs')
plt.ylabel('loss')
plt.yscale('log') 
plt.legend()
plt.show()

# TESTING COMMENT THIS SECTION OUT IF STILL TRAINING

def evaluate_test(model, loader, loss_fn, device):
    model.eval()
    all_preds = []
    all_targets = []
    total_loss = []
    with torch.no_grad():
        for batch in loader:
            x, y = get_batch(batch, device)
            pred = model(x)
            loss = loss_fn(pred, y)
            total_loss.append(loss.item())
            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())
    all_preds   = torch.cat(all_preds,   dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    return np.mean(total_loss), all_preds, all_targets

def plot_predictions(preds, targets, model_name, n_samples=4):
    # We now use 2 rows per sample (one for U, one for V)
    fig, axes = plt.subplots(n_samples * 2, 3, figsize=(12, 3 * n_samples * 2))
    channel_names = ['Substance U', 'Substance V']

    for i in range(n_samples):
        for ch in range(2):
            # Calculate the actual row in the subplot grid
            row_idx = i * 2 + ch
            
            gt   = targets[i, ch].numpy()
            pred = preds[i, ch].numpy()
            err  = np.abs(gt - pred)

            ax_row = axes[row_idx]

            # Column 0: Ground Truth
            im0 = ax_row[0].imshow(gt, cmap='RdBu_r')
            ax_row[0].set_title(f'Sample {i} {channel_names[ch]}\nGround Truth')
            fig.colorbar(im0, ax=ax_row[0], fraction=0.046, pad=0.04)

            # Column 1: Prediction
            im1 = ax_row[1].imshow(pred, cmap='RdBu_r')
            ax_row[1].set_title(f'Prediction\n({model_name})')
            fig.colorbar(im1, ax=ax_row[1], fraction=0.046, pad=0.04)

            # Column 2: Error
            im2 = ax_row[2].imshow(err, cmap='hot')
            ax_row[2].set_title('Absolute Error')
            fig.colorbar(im2, ax=ax_row[2], fraction=0.046, pad=0.04)

            for ax in ax_row:
                ax.axis('off')

    fig.suptitle(f'{model_name} — Detailed Test Analysis', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{model_name}_predictions.png')
    plt.show()

# Run everything
loss_fn = nn.MSELoss()

eq_test_loss, eq_preds, eq_targets = evaluate_test(equivariant_model, test_loader, loss_fn, DEVICE)
bl_test_loss, bl_preds, bl_targets = evaluate_test(baseline_model,    test_loader, loss_fn, DEVICE)

print(f"Equivariant Test Loss: {eq_test_loss:.6f}")
print(f"Baseline Test Loss:    {bl_test_loss:.6f}")

plot_predictions(eq_preds, eq_targets, model_name="EquivariantCNN")
plot_predictions(bl_preds, bl_targets, model_name="BaselineCNN")
