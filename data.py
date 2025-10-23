import rdkit
from torch_geometric.datasets import MoleculeNet
from rdkit import Chem
from rdkit.Chem.Draw import IPythonConsole

# Load the ESOL dataset
data = MoleculeNet(root=".", name="ESOL")

# Investigating the dataset
print("Dataset type: ", type(data))
print("Dataset features: ", data.num_features)
print("Dataset target: ", data.num_classes)
print("Dataset length: ", data.len)
print("Dataset sample: ", data[0])
print("Sample  nodes: ", data[0].num_nodes)
print("Sample  edges: ", data[0].num_edges)
print("Sample SMILES: ", data[0]["smiles"])
print("Sample graph: ", Chem.MolFromSmiles(data[1]["smiles"]))

molecule = Chem.MolFromSmiles(data[0]["smiles"])
print("Molecule graph: ", molecule)
