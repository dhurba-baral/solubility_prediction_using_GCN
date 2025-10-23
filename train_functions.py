from torch_geometric.loader import DataLoader
from model import GCN

def train(model, optimizer, loss_fn, loader, device):
    for batch in loader:
        batch.to(device)
        optimizer.zero_grad()
        pred, embedding = model(batch.x.float(), batch.edge_index, batch.batch)
        loss = loss_fn(pred, batch.y)
        loss.backward()
        optimizer.step()
    return loss, embedding