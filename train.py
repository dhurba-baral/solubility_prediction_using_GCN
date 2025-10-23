import torch
from torch_geometric.data import DataLoader
from model import GCN
from train_functions import train
from torch_geometric.datasets import MoleculeNet
import matplotlib.pyplot as plt

data = MoleculeNet(root=".", name="ESOL")

model = GCN(in_channels = data.num_features, hidden_channels = 64, out_channels = 1)
print(model)
print("Number of parameters: ", sum(p.numel() for p in model.parameters()))

# Root mean squared error
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0007)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Wrap data in a data loader
data_size = len(data)
NUM_GRAPHS_PER_BATCH = 64
loader = DataLoader(data[:int(data_size * 0.8)],
                    batch_size=NUM_GRAPHS_PER_BATCH, shuffle=True)
test_loader = DataLoader(data[int(data_size * 0.8):],
                         batch_size=NUM_GRAPHS_PER_BATCH, shuffle=True)

# Train the model
losses = []
for epoch in range(100):
    loss, embedding = train(model, optimizer, loss_fn, loader, device)
    losses.append(loss.item())
    if epoch % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

#plot the losses
plt.plot(losses)
plt.show()