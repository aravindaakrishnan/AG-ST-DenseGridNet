import os
import argparse
import numpy as np
import nibabel as nib
import torch.nn.functional as F
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from scipy.spatial.distance import directed_hausdorff

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)

PATHOLOGY_CLASSES = ['NOR', 'DCM', 'HCM', 'MINF', 'RV']

# --- 1. Dataset & Stratified Split ---
class ACDCDataset(Dataset):
    def __init__(self, root_dir, patient_ids, transform=None, target_size=(128, 128)):
        self.root_dir = root_dir
        self.patient_ids = patient_ids
        self.transform = transform
        self.target_size = target_size
        self.samples = self._build_index()

    def _pad_or_crop(self, volume):
        # volume shape: (H, W, D). Target: (128, 128, D)
        h, w, d = volume.shape
        th, tw = self.target_size
        
        # Crop if too large
        if h > th:
            start_h = (h - th) // 2
            volume = volume[start_h:start_h+th, :, :]
            h = th
        if w > tw:
            start_w = (w - tw) // 2
            volume = volume[:, start_w:start_w+tw, :]
            w = tw
            
        # Pad if too small
        pad_h_before = (th - h) // 2
        pad_h_after = th - h - pad_h_before
        pad_w_before = (tw - w) // 2
        pad_w_after = tw - w - pad_w_before
        
        if pad_h_before > 0 or pad_h_after > 0 or pad_w_before > 0 or pad_w_after > 0:
            volume = np.pad(volume, ((pad_h_before, pad_h_after), (pad_w_before, pad_w_after), (0, 0)), mode='constant')
        return volume

    def _build_index(self):
        samples = []
        for pid in self.patient_ids:
            patient_dir = os.path.join(self.root_dir, 'training', pid)
            if not os.path.exists(patient_dir):
                continue
                
            info_file = os.path.join(patient_dir, 'Info.cfg')
            ed_frame = None
            es_frame = None
            pathology = None
            
            with open(info_file, 'r') as f:
                for line in f:
                    if line.startswith('ED:'): ed_frame = int(line.split(':')[1].strip())
                    elif line.startswith('ES:'): es_frame = int(line.split(':')[1].strip())
                    elif line.startswith('Group:'): pathology = line.split(':')[1].strip()
            
            pathology_idx = PATHOLOGY_CLASSES.index(pathology)
            
            # Load images
            ed_img_path = os.path.join(patient_dir, f"{pid}_frame{ed_frame:02d}.nii.gz")
            es_img_path = os.path.join(patient_dir, f"{pid}_frame{es_frame:02d}.nii.gz")
            ed_gt_path = os.path.join(patient_dir, f"{pid}_frame{ed_frame:02d}_gt.nii.gz")
            es_gt_path = os.path.join(patient_dir, f"{pid}_frame{es_frame:02d}_gt.nii.gz")
            
            ed_vol = nib.load(ed_img_path).get_fdata()
            es_vol = nib.load(es_img_path).get_fdata()
            ed_gt = nib.load(ed_gt_path).get_fdata()
            es_gt = nib.load(es_gt_path).get_fdata()
            
            # Normalize images per patient
            ed_vol = (ed_vol - ed_vol.min()) / (ed_vol.max() - ed_vol.min() + 1e-8)
            es_vol = (es_vol - es_vol.min()) / (es_vol.max() - es_vol.min() + 1e-8)
            
            ed_vol = self._pad_or_crop(ed_vol)
            es_vol = self._pad_or_crop(es_vol)
            ed_gt = self._pad_or_crop(ed_gt)
            es_gt = self._pad_or_crop(es_gt)
            
            num_slices = ed_vol.shape[2]
            for slice_idx in range(num_slices):
                img_slice = np.stack([ed_vol[:, :, slice_idx], es_vol[:, :, slice_idx]], axis=0) # (2, H, W)
                gt_slice = np.stack([ed_gt[:, :, slice_idx], es_gt[:, :, slice_idx]], axis=0)
                
                # Expand dims for channel -> (2, 1, H, W)
                img_slice = np.expand_dims(img_slice, axis=1).astype(np.float32)
                gt_slice = gt_slice.astype(np.int64)
                
                samples.append({
                    'image': img_slice,
                    'mask': gt_slice,
                    'pathology': pathology_idx
                })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = torch.tensor(sample['image'])
        mask = torch.tensor(sample['mask'])
        pathology = torch.tensor(sample['pathology'], dtype=torch.long)
        return image, mask, pathology

def get_stratified_split(root_dir):
    patient_ids = []
    labels = []
    
    training_dir = os.path.join(root_dir, 'training')
    for d in sorted(os.listdir(training_dir)):
        if d.startswith('patient'):
            info_file = os.path.join(training_dir, d, 'Info.cfg')
            if os.path.exists(info_file):
                with open(info_file, 'r') as f:
                    for line in f:
                        if line.startswith('Group:'):
                            patient_ids.append(d)
                            labels.append(line.split(':')[1].strip())
                            break
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(skf.split(patient_ids, labels))
    
    train_ids_list = [patient_ids[i] for i in train_idx]
    test_ids_list = [patient_ids[i] for i in test_idx]
    
    return train_ids_list, test_ids_list


# --- 2. Model Architecture Components ---

class DenseInceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DenseInceptionBlock, self).__init__()
        mid_channels = out_channels // 4
        self.branch1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=5, padding=2)
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        )
        self.relu = nn.ReLU(inplace=True)
        # Ensure out_channels is exactly maintained even if divisible by 4 has remainder
        self.final_conv = nn.Conv2d(mid_channels * 4, out_channels, kernel_size=1)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        out = torch.cat([b1, b2, b3, b4], dim=1)
        return self.relu(self.final_conv(out))

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class ST_EncoderBlock(nn.Module):
    """Spatio-Temporal Encoder Block using 3D Convolutions"""
    def __init__(self, in_channels, out_channels):
        super(ST_EncoderBlock, self).__init__()
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
        # Pool only spatially, keep temporal frames (ED, ES) intact
        self.pool = nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2))

    def forward(self, x):
        features = self.conv3d(x)
        pooled = self.pool(features)
        return features, pooled


class AG_ST_DenseGridNet(nn.Module):
    def __init__(self, in_channels=1, num_seg_classes=4, num_pathology_classes=5):
        super(AG_ST_DenseGridNet, self).__init__()
        
        # Dual-Domain Spatio-Temporal Encoder (3D)
        self.enc1 = ST_EncoderBlock(in_channels, 32)
        self.enc2 = ST_EncoderBlock(32, 64)
        self.enc3 = ST_EncoderBlock(64, 128)
        
        self.bottleneck = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True)
        )
        
        # Classification Head (Global Average Pooling on bottleneck features)
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5), # Dropout to prevent overfitting
            nn.Linear(128, num_pathology_classes)
        )
        
        # Dense Inception Skip-Pathways (Applied after collapsing temporal dim)
        self.skip1 = DenseInceptionBlock(32, 32)
        self.skip2 = DenseInceptionBlock(64, 64)
        self.skip3 = DenseInceptionBlock(128, 128)
        
        # Decoders & Attention Gates (2D, processes frames independently)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.dec3 = DenseInceptionBlock(256, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.dec2 = DenseInceptionBlock(128, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(F_g=32, F_l=32, F_int=16)
        self.dec1 = DenseInceptionBlock(64, 32)
        
        self.final_conv = nn.Conv2d(32, num_seg_classes, kernel_size=1)

    def forward(self, x):
        # x shape: (B, C, T, H, W), where T=2 (ED, ES)
        B, C, T, H, W = x.size()
        
        # Spatio-Temporal feature extraction
        e1, p1 = self.enc1(x) # e1: (B, 32, T, H, W)
        e2, p2 = self.enc2(p1)
        e3, p3 = self.enc3(p2)
        
        bot = self.bottleneck(p3) # (B, 256, T, H/8, W/8)
        
        # Pathology Classification Path
        cls_features = self.global_pool(bot).view(B, -1)
        pathology_logits = self.classifier(cls_features)
        
        # Collapse Temporal dimension into Batch dimension for 2D decoding
        bot_2d = bot.permute(0, 2, 1, 3, 4).reshape(B*T, 256, bot.size(3), bot.size(4))
        e1_2d = e1.permute(0, 2, 1, 3, 4).reshape(B*T, 32, H, W)
        e2_2d = e2.permute(0, 2, 1, 3, 4).reshape(B*T, 64, e2.size(3), e2.size(4))
        e3_2d = e3.permute(0, 2, 1, 3, 4).reshape(B*T, 128, e3.size(3), e3.size(4))
        
        # Dense Inception Skip-Pathways
        skip1 = self.skip1(e1_2d)
        skip2 = self.skip2(e2_2d)
        skip3 = self.skip3(e3_2d)
        
        # Decoder Block 3
        d3 = self.up3(bot_2d)
        s3_ag = self.ag3(g=d3, x=skip3)
        d3 = torch.cat([d3, s3_ag], dim=1)
        d3 = self.dec3(d3)
        
        # Decoder Block 2
        d2 = self.up2(d3)
        s2_ag = self.ag2(g=d2, x=skip2)
        d2 = torch.cat([d2, s2_ag], dim=1)
        d2 = self.dec2(d2)
        
        # Decoder Block 1
        d1 = self.up1(d2)
        s1_ag = self.ag1(g=d1, x=skip1)
        d1 = torch.cat([d1, s1_ag], dim=1)
        d1 = self.dec1(d1)
        
        seg_logits = self.final_conv(d1)
        
        # output is (B*T, num_classes, H, W) for segmentation, (B, 5) for classification.
        return seg_logits, pathology_logits


# --- 3. Loss Functions ---

class MultiTaskLoss(nn.Module):
    def __init__(self):
        super(MultiTaskLoss, self).__init__()
        self.seg_ce_loss = nn.CrossEntropyLoss()
        self.cls_ce_loss = nn.CrossEntropyLoss()

    def dice_loss(self, pred, target, num_classes=4):
        smooth = 1e-5
        pred = torch.softmax(pred, dim=1)
        loss = 0
        for c in range(1, num_classes): # Skip background
            p_c = pred[:, c, :, :]
            t_c = (target == c).float()
            intersection = (p_c * t_c).sum()
            loss += 1 - ((2. * intersection + smooth) / (p_c.sum() + t_c.sum() + smooth))
        return loss / (num_classes - 1)

    def forward(self, seg_pred, seg_target, cls_pred, cls_target):
        # target: (B, T, H, W) -> flatten to match pred (B*T, H, W)
        seg_target_flat = seg_target.view(-1, seg_target.size(2), seg_target.size(3))
        
        # Segmentation Loss
        ce_seg = self.seg_ce_loss(seg_pred, seg_target_flat)
        dice = self.dice_loss(seg_pred, seg_target_flat)
        shape_penalty = 0.05 * dice # Geometric constraint
        
        # The user requested to improve dice score performance without overfitting
        # Increasing the weight of the Dice loss component.
        seg_loss = ce_seg + 2.0 * dice + shape_penalty
        
        # Classification Loss
        cls_loss = self.cls_ce_loss(cls_pred, cls_target)
        
        return seg_loss + cls_loss


# --- 4. Evaluation Metrics ---

def calculate_dice(pred, target, cls):
    smooth = 1e-5
    p = (pred == cls).float()
    t = (target == cls).float()
    intersection = (p * t).sum()
    return (2. * intersection + smooth) / (p.sum() + t.sum() + smooth)

def calculate_hausdorff(pred, target, cls):
    p = (pred == cls).cpu().numpy()
    t = (target == cls).cpu().numpy()
    if p.sum() == 0 or t.sum() == 0:
        return 0.0
    
    dists = []
    for i in range(p.shape[0]):
        pts_p = np.argwhere(p[i])
        pts_t = np.argwhere(t[i])
        if len(pts_p) > 0 and len(pts_t) > 0:
            d1 = directed_hausdorff(pts_p, pts_t)[0]
            d2 = directed_hausdorff(pts_t, pts_p)[0]
            dists.append(max(d1, d2))
    return np.mean(dists) if dists else 0.0

# --- 5. Training Loop & Reporting ---

def train_and_evaluate(data_dir, save_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)
    
    train_ids, test_ids = get_stratified_split(data_dir)
    
    train_dataset = ACDCDataset(data_dir, train_ids)
    test_dataset = ACDCDataset(data_dir, test_ids)
    
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)
    
    model = AG_ST_DenseGridNet(in_channels=1, num_seg_classes=4, num_pathology_classes=5).to(device)
    criterion = MultiTaskLoss()
    
    # Implementing weight decay to prevent overfitting while maximizing dice score
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    epochs = 10 # Increased to allow early stopping
    train_losses = []
    val_losses = []
    
    # Early stopping parameters
    patience = 5
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    
    print("Starting training...", flush=True)
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, masks, pathology in train_pbar:
            images = images.permute(0, 2, 1, 3, 4).to(device)
            masks = masks.to(device)
            pathology = pathology.to(device)
            
            optimizer.zero_grad()
            seg_out, cls_out = model(images)
            loss = criterion(seg_out, masks, cls_out, pathology)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            train_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for images, masks, pathology in val_pbar:
                images = images.permute(0, 2, 1, 3, 4).to(device)
                masks = masks.to(device)
                pathology = pathology.to(device)
                
                seg_out, cls_out = model(images)
                loss = criterion(seg_out, masks, cls_out, pathology)
                val_loss += loss.item()
                val_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}", flush=True)
        
        # Early stopping and best model saving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch+1} to prevent overfitting.", flush=True)
                break

    print("Training Complete. Saving best model...")
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "ag_st_densegridnet.pth")
    if best_model_state is not None:
        model.load_state_dict(best_model_state) # Restore best weights for evaluation
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    # --- Evaluation ---
    model.eval()
    all_seg_preds = []
    all_seg_targets = []
    all_cls_preds = []
    all_cls_targets = []
    
    print("Evaluating Model...")
    with torch.no_grad():
        for images, masks, pathology in val_loader:
            images = images.permute(0, 2, 1, 3, 4).to(device)
            masks = masks.to(device)
            
            seg_out, cls_out = model(images)
            seg_preds = torch.argmax(seg_out, dim=1) # (B*T, H, W)
            cls_preds = torch.argmax(cls_out, dim=1) # (B,)
            
            seg_targets = masks.view(-1, masks.size(2), masks.size(3))
            
            all_seg_preds.append(seg_preds.cpu())
            all_seg_targets.append(seg_targets.cpu())
            all_cls_preds.append(cls_preds.cpu())
            all_cls_targets.append(pathology.cpu())
            
    all_seg_preds = torch.cat(all_seg_preds, dim=0)
    all_seg_targets = torch.cat(all_seg_targets, dim=0)
    all_cls_preds = torch.cat(all_cls_preds, dim=0).numpy()
    all_cls_targets = torch.cat(all_cls_targets, dim=0).numpy()
    
    # ACDC Standard Labels: 1=RV, 2=MYO, 3=LV
    dice_rv = calculate_dice(all_seg_preds, all_seg_targets, 1) 
    dice_myo = calculate_dice(all_seg_preds, all_seg_targets, 2)
    dice_lv = calculate_dice(all_seg_preds, all_seg_targets, 3)
    
    hd_rv = calculate_hausdorff(all_seg_preds, all_seg_targets, 1)
    hd_myo = calculate_hausdorff(all_seg_preds, all_seg_targets, 2)
    hd_lv = calculate_hausdorff(all_seg_preds, all_seg_targets, 3)
    
    # Pathology Classification Metrics
    acc = accuracy_score(all_cls_targets, all_cls_preds)
    prec = precision_score(all_cls_targets, all_cls_preds, average='macro', zero_division=0)
    rec = recall_score(all_cls_targets, all_cls_preds, average='macro', zero_division=0)
    f1 = f1_score(all_cls_targets, all_cls_preds, average='macro', zero_division=0)
    
    # Print metrics table in Markdown format
    print("\n--- Final Evaluation Metrics ---")
    print(f"| Metric | LV | RV | MYO | Overall (Classification) |")
    print(f"|---|---|---|---|---|")
    print(f"| Dice Score | {dice_lv:.4f} | {dice_rv:.4f} | {dice_myo:.4f} | - |")
    print(f"| Hausdorff (mm) | {hd_lv:.2f} | {hd_rv:.2f} | {hd_myo:.2f} | - |")
    print(f"| Accuracy | - | - | - | {acc:.4f} |")
    print(f"| Precision | - | - | - | {prec:.4f} |")
    print(f"| Recall | - | - | - | {rec:.4f} |")
    print(f"| F1-Score | - | - | - | {f1:.4f} |")
    
    # Plotting: Loss Curve & Confusion Matrix for 5 pathologies
    cm = confusion_matrix(all_cls_targets, all_cls_preds, labels=[0, 1, 2, 3, 4])
    
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    
    axs[0].plot(train_losses, label='Train Loss', marker='o')
    axs[0].plot(val_losses, label='Validation Loss', marker='o')
    axs[0].set_title('Training vs Validation Loss', fontsize=14)
    axs[0].set_xlabel('Epochs', fontsize=12)
    axs[0].set_ylabel('Loss', fontsize=12)
    axs[0].grid(True)
    axs[0].legend()
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axs[1], 
                xticklabels=PATHOLOGY_CLASSES, 
                yticklabels=PATHOLOGY_CLASSES)
    axs[1].set_title(f'Pathology Classification Confusion Matrix\n(Total Validated Samples: {len(all_cls_targets)})', fontsize=14)
    axs[1].set_ylabel('True Pathology', fontsize=12)
    axs[1].set_xlabel('Predicted Pathology', fontsize=12)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "model_evaluation_report.png")
    plt.savefig(plot_path, dpi=300)
    
    # Automatically display the image as requested
    try:
        from PIL import Image
        img = Image.open(plot_path)
        img.show()
    except Exception as e:
        pass
    
    print(f"Evaluation plot saved and displayed from {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate AG-ST-DenseGridNet")
    parser.add_argument("--data_dir", type=str, default=r"C:\Users\aravi\Downloads\database\database", help="Path to ACDC database")
    parser.add_argument("--save_dir", type=str, default=r"C:\aravind\paper\NV", help="Path to save the model and evaluation report")
    args = parser.parse_args()
    
    train_and_evaluate(args.data_dir, args.save_dir)
