import shutil
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm
from opendataval.dataloader.datasets.imagesets import FolderDataset

cache_dir = Path("data_files/cifar10-embeddings")
embed_path = cache_dir / "CIFAR10_embed"

# Καθαρισμός τυχόν μισοτελειωμένου cache από την προηγούμενη απόπειρα
if embed_path.exists():
    shutil.rmtree(embed_path)

img2vec_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

data = CIFAR10(root=cache_dir, download=False, transform=img2vec_transforms)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Υπολογισμός CIFAR-10 embeddings σε {device} (50.000 εικόνες, batch_size=64)...")

embedder = resnet50(weights=ResNet50_Weights.DEFAULT).to(device)
embedder.fc = nn.Identity()
embedder.eval()

folder_dataset = FolderDataset(embed_path)
loader = DataLoader(data, batch_size=64, pin_memory=False, num_workers=2)

with torch.no_grad():
    for batch_num, (img, _) in tqdm(enumerate(loader), total=len(loader)):
        img = img.to(device)
        embedding = embedder(img).detach().cpu()
        folder_dataset.write(batch_num, embedding)

folder_dataset.save()
print(f"[OK] Αποθηκεύτηκαν επιτυχώς στο {embed_path}")
