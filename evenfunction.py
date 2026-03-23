'''
Creating a neural network with constraints on symmetry (only learns even functions) 
Author: Sarah Odeh (NYU)
For further clarifications, see 'my understanding of the workflow (ps2)
'''

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Setting random seed for reproducibility
torch.manual_seed(17)

# Test functions
cos_fn = lambda x: torch.cos(x)
poly_even_fn = lambda x: x**4 -3*x**2 + 2
poly_odd_fn = lambda x: x**3

# Making data
def make_data(f, n_train=15, n_val=10, n_test=200, x_range=(-5,5), noise=0.1):
    
    n_noisy = n_train + n_val
    x_noisy = torch.FloatTensor(n_noisy).uniform_(*x_range)    
    y_noisy = f(x_noisy) + noise * torch.randn(n_noisy)

    I = torch.randperm(n_noisy)
    I_train = I[0:n_train]
    I_val = I[n_train:n_noisy]

    x_train = x_noisy[I_train]
    y_train = y_noisy[I_train]

    x_val = x_noisy[I_val]
    y_val = y_noisy[I_val]

    x_test = torch.linspace(*x_range, n_test)
    y_test = f(x_test)

    return x_train, y_train, x_val, y_val, x_test, y_test

# Unrestricted NN
class baseNN(nn.Module):
    def __init__(self, hidden_dims):
        super().__init__()
        
        layers = []
        in_dim = 1 # since we are inputting a single x value each time

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        
        layers.append(nn.Linear(hidden_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x.unsqueeze(-1)).squeeze(-1)
            
# Restricted NN
class evenNN(nn.Module):
    def __init__(self, hidden_dims):
        super().__init__()
        
        layers = []
        in_dim = 1

        for hidden_dim in hidden_dims: 
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return (self.network(x.unsqueeze(-1)) + self.network(-x.unsqueeze(-1))).squeeze(-1) 
    
# Define models

base = baseNN(hidden_dims = [64, 64, 64])
even = evenNN(hidden_dims = [64, 64, 64])

# Generate data

datasets = {
    cos_fn: make_data(cos_fn),
    poly_even_fn: make_data(poly_even_fn),
    poly_odd_fn: make_data(poly_odd_fn),
}

#print(datasets)

# Training and validation function

def train(model, f, n_epochs = 1000, lr = 0.001):
    x_train, y_train, x_val, y_val, x_test, y_test = datasets[f]

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    for epoch in range(n_epochs):
        model.train()
        prediction = model(x_train)
        loss = loss_fn(prediction, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            model.eval()
            train_preds = model(x_train)
            valid_preds = model(x_val)

            train_loss = loss_fn(train_preds, y_train)
            valid_loss = loss_fn(valid_preds, y_val)

            train_losses.append(train_loss.item())
            val_losses.append(valid_loss.item())

    return model, x_test, y_test, train_losses, val_losses

# Train and validate model
f = poly_even_fn # CHANGE THIS TO TEST OTHER FUNCTIONS
hidden = [64, 64, 64]

base_trained, base_x_test, base_y_test, base_train_losses, base_val_losses = train(baseNN(hidden), f)
even_trained, even_x_test, even_y_test, even_train_losses, even_val_losses = train(evenNN(hidden), f)

#print(base_y_test)
#print(even_y_test)

# Test

with torch.no_grad():
    base_preds = base_trained(base_x_test).squeeze().numpy()
    even_preds = even_trained(even_x_test).squeeze().numpy()
    
y_test = base_y_test.squeeze().numpy() # even and base are the same
x_test = base_x_test.squeeze().numpy()

# Plot 
plt.figure(figsize=(5,5))
plt.scatter(x_test, base_preds, s=5, label = 'base NN')
plt.scatter(x_test, even_preds, s=3, label = 'even NN')
plt.plot(x_test, y_test, label ='cos(x)')
plt.xlabel('x')
plt.ylabel('y')
plt.title('x^4-3x^2+2')
plt.legend()
plt.savefig('evenpoly.png')
#plt.show()

