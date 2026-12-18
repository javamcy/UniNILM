"""UniNILM: A Lightweight Multi-Output Network with Bidirectional Mamba
and Day-Type Adaptive Gating for Edge NILM.

Training / evaluation entry point. Defines the data pipeline, the UniNILM
model, and the unified protocol used to produce the main results on the
aligned AMPds2 (8 appliances) and UKDALE (5 appliances) CSVs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import time
import os
import json
import argparse
import psutil
from torch.utils.data import Dataset, DataLoader

try:
    import mamba_ssm
    _HAS_MAMBA = True
except ImportError:
    _HAS_MAMBA = False
    print("[WARN] mamba_ssm not installed, a pure-PyTorch SSM fallback block is used")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.environ.get('AMPDS2_PATH', os.path.join(SCRIPT_DIR, 'data', 'ampds2_aligned.csv'))
RESULT_DIR = os.path.join(SCRIPT_DIR, 'trained_models')

APPLIANCE_NAMES = ['BME', 'DWE', 'FGE', 'TVE', 'RSE', 'DNE', 'HPE', 'CWE']
N_APPLIANCES = 8

TRAIN_SIZE = 1440 * 7 * 8  # 80640 (8 weeks)
VAL_SIZE = 1440 * 7 * 8    # 80640 (8 weeks)
SEQ_LENGTH = 480


class NILMDataset(Dataset):
    def __init__(self, data_path, seq_length=480, split='train', 
                 train_size=TRAIN_SIZE, val_size=VAL_SIZE, appliance_idx=None,
                 sp0_offset=0, appliance_columns=None, use_day_type=True):
        """
        Args:
            use_day_type: whether to enable day-type features (weekday/weekend distinction)
        """
        self.seq_length = seq_length
        self.split = split
        self.appliance_idx = appliance_idx
        self.use_day_type = use_day_type
        
        if appliance_columns is None:
            appliance_columns = APPLIANCE_NAMES
        self.appliance_columns = appliance_columns
        
        print(f"Loading data from {data_path}...", flush=True)
        df = pd.read_csv(data_path)
        
        self.timestamps = df['unix_ts'].values.astype(np.int64)
        self.appliance_data_raw = df[self.appliance_columns].values.astype(np.float32)
        self.total_power_raw = df['SP'].values.astype(np.float32)
        
        # ========== Day-type feature extraction ==========
        if self.use_day_type:
            datetimes = pd.to_datetime(self.timestamps, unit='s')
            # Day of week (0=Monday, 6=Sunday) normalized to [0,1]
            self.weekday_norm = datetimes.dayofweek.values.astype(np.float32) / 6.0
            # Weekend flag (Saturday=5, Sunday=6)
            self.is_weekend = (datetimes.dayofweek >= 5).astype(np.float32)
            # Weekday flag
            self.is_weekday = (datetimes.dayofweek < 5).astype(np.float32)
            # Hour (0-23) normalized to [0,1]
            self.hour_norm = datetimes.hour.values.astype(np.float32) / 23.0
            # Minute (0-59) normalized to [0,1]
            self.minute_norm = datetimes.minute.values.astype(np.float32) / 59.0
            # Combined features: [weekday_norm, is_weekend, is_weekday, hour_norm, minute_norm]
            self.day_type_features = np.stack([
                self.weekday_norm,
                self.is_weekend,
                self.is_weekday,
                self.hour_norm,
                self.minute_norm
            ], axis=-1)
            print(f"  Day-type features (5-dim): {self.day_type_features.shape}", flush=True)
        
        if sp0_offset > 0:
            self.total_power_raw = self.total_power_raw[sp0_offset:]
            self.appliance_data_raw = self.appliance_data_raw[sp0_offset:]
            self.timestamps = self.timestamps[sp0_offset:]
            if self.use_day_type:
                self.day_type_features = self.day_type_features[sp0_offset:]
            print(f"  Skipped first {sp0_offset} rows with SP=0, remaining: {len(self.total_power_raw)}", flush=True)
        
        # Normalization
        train_mean = self.total_power_raw[:train_size].mean()
        train_std = self.total_power_raw[:train_size].std() + 1e-8
        self.total_power_norm = (self.total_power_raw - train_mean) / train_std
        
        n_samples = len(self.total_power_raw) - seq_length
        train_end = train_size
        val_end = train_size + val_size
        
        if split == 'train':
            self.indices = np.arange(0, train_end - seq_length)
        elif split == 'val':
            self.indices = np.arange(train_end, val_end - seq_length)
        else:
            self.indices = np.arange(val_end, n_samples)
        
        print(f"{split} samples: {len(self.indices)}", flush=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        end = start + self.seq_length
        
        total_norm = self.total_power_norm[start:end].reshape(-1, 1)
        total_raw = self.total_power_raw[start:end]
        
        if self.appliance_idx is not None:
            target = self.appliance_data_raw[start:end, self.appliance_idx:self.appliance_idx+1]
        else:
            target = self.appliance_data_raw[start:end]
        
        if self.use_day_type:
            day_type = self.day_type_features[start:end]  # [seq_len, 5]
            return (
                torch.FloatTensor(total_norm),
                torch.FloatTensor(total_raw),
                torch.FloatTensor(target),
                torch.LongTensor([start]),
                torch.FloatTensor(day_type)
            )
        else:
            return (
                torch.FloatTensor(total_norm),
                torch.FloatTensor(total_raw),
                torch.FloatTensor(target),
                torch.LongTensor([start])
            )


class ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
    def forward(self, x):
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


if _HAS_MAMBA:
    class BidirectionalMambaBlock(nn.Module):
        def __init__(self, d_model=64, d_state=16, d_conv=4, expand=2):
            super().__init__()
            self.mamba_forward = mamba_ssm.Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            self.mamba_backward = mamba_ssm.Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x):
            fwd = self.mamba_forward(x)
            x_rev = torch.flip(x, dims=[1])
            rev = self.mamba_backward(x_rev)
            rev = torch.flip(rev, dims=[1])
            return self.norm(fwd + rev)
else:
    class BidirectionalMambaBlock(nn.Module):
        def __init__(self, d_model=64, d_state=16, d_conv=4, expand=2):
            super().__init__()
            self.d_model = d_model
            self.d_inner = int(d_model * expand)
            self.in_proj = nn.Linear(d_model, self.d_inner * 2)
            self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv-1)
            self.out_proj = nn.Linear(self.d_inner, d_model)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x):
            residual = x
            x = self.norm(x)
            x_proj = self.in_proj(x)
            x_conv, x_ssm = x_proj.chunk(2, dim=-1)
            x_conv = x_conv.transpose(1, 2)
            x_conv = self.conv1d(x_conv)[:, :, :x.size(1)]
            x_conv = F.silu(x_conv).transpose(1, 2)
            x_out = self.out_proj(x_conv + x_ssm)
            return residual + x_out


class UniNILM(nn.Module):
    """
    UniNILM with True Day-type Gating for Daily Pattern Adjustment.
    Supports gating adjustment with multi-dimensional temporal features such as weekday/weekend/hour/minute.
    """
    def __init__(self, input_dim=1, n_appliances=8, d_model=64, day_type_dim=5):
        super().__init__()
        self.n_appliances = n_appliances
        self.d_model = d_model
        self.day_type_dim = day_type_dim

        # 3-channel input projection (power, diff, log)
        self.input_proj = nn.Linear(3, d_model)

        # Local convolutional feature extraction
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            ResidualConvBlock(d_model)
        )

        # 3 bidirectional Mamba layers
        self.mamba_layers = nn.ModuleList([
            BidirectionalMambaBlock(d_model, d_state=16, d_conv=4, expand=2)
            for _ in range(3)
        ])

        # ========== True Day-type Gating ==========
        # Day-type feature projection
        self.day_type_proj = nn.Sequential(
            nn.Linear(day_type_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        
        # Gating network: fuses Mamba features and day-type features
        self.day_type_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Sigmoid()  # Output in [0,1]; the gate value varies across weekday/weekend and time of day
        )
        
        # Learnable scaling factor controlling gating strength
        self.gate_scale = nn.Parameter(torch.ones(1) * 0.5)
        
        # Optional residual connection weight
        self.residual_weight = nn.Parameter(torch.ones(1) * 0.1)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, n_appliances)
        )

    def forward(self, x, total_raw=None, sample_positions=None, day_type=None):
        """
        Args:
            x: normalized total power [B, T, 1]
            total_raw: raw total power [B, T]
            sample_positions: start position of each sample
            day_type: day-type features [B, T, day_type_dim]
                      containing: [weekday_norm, is_weekend, is_weekday, hour_norm, minute_norm]
        """
        power = x.squeeze(-1)

        # Compute differenced and logarithmic features
        if total_raw is not None:
            diff_raw = torch.diff(total_raw, dim=1, prepend=total_raw[:, :1])
            log_raw = torch.log1p(torch.clamp(total_raw, min=0))
        else:
            diff_raw = torch.zeros_like(power)
            log_raw = torch.zeros_like(power)

        diff_mean = diff_raw.mean(dim=1, keepdim=True)
        diff_std = diff_raw.std(dim=1, keepdim=True) + 1e-8
        diff = (diff_raw - diff_mean) / diff_std

        log_mean = log_raw.mean(dim=1, keepdim=True)
        log_std = log_raw.std(dim=1, keepdim=True) + 1e-8
        log_val = (log_raw - log_mean) / log_std

        # 3-channel features
        h_3ch = torch.stack([power, diff, log_val], dim=-1)
        h = self.input_proj(h_3ch)

        # Local convolution
        h = h.transpose(1, 2)
        h = self.local_conv(h)
        h = h.transpose(1, 2)

        # Bidirectional Mamba layers
        for mamba_layer in self.mamba_layers:
            h = mamba_layer(h)

        # ========== Day-type Gating (Daily Pattern Adjustment) ==========
        if day_type is not None:
            # Project day-type features into the same space
            day_embed = self.day_type_proj(day_type)  # [B, T, d_model]
            
            # Fuse features with day-type information
            combined = torch.cat([h, day_embed], dim=-1)
            gate = self.day_type_gate(combined)  # [B, T, d_model]
            
            # Apply gating: gate values adapt automatically across weekday/weekend and time of day
            # Formula: h_out = h * (1 + scale * (2*gate - 1))
            h = h * (1 + self.gate_scale * (2 * gate - 1))
            
            # Optional: add residual connection to preserve the original information
            h = h + self.residual_weight * day_embed
        else:
            # Fallback: use self-gating when day-type features are unavailable
            gate = self.day_type_gate(torch.cat([h, h], dim=-1))
            h = h * (1 + self.gate_scale * (2 * gate - 1))

        # Output
        output = self.output_proj(h)
        return output, None, None, None


def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def masked_mse(output, target_raw):
    """MSE over the entries whose ground truth is available (NaN entries are ignored)."""
    valid = ~torch.isnan(target_raw)
    if not valid.any():
        return F.mse_loss(output, output)
    return F.mse_loss(output[valid], target_raw[valid])


def train_model(model, train_loader, val_loader, n_epochs, lr, device,
                save_path=None, log_prefix=""):
    ckpt_path = save_path.replace('.pt', '_ckpt.pt') if save_path else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)

    best_score = float('inf')
    best_mae = float('inf')
    best_rmse = float('inf')
    best_epoch = 0
    epoch_times = []
    max_memory = 0
    start_epoch = 0
    recent_val_maes = []

    if ckpt_path and os.path.exists(ckpt_path):
        print(f"{log_prefix}  Resuming from checkpoint...", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch']
        best_score = ckpt.get('best_score', float('inf'))
        best_mae = ckpt.get('best_mae', float('inf'))
        best_rmse = ckpt.get('best_rmse', float('inf'))
        best_epoch = ckpt.get('best_epoch', 0)
        epoch_times = ckpt.get('epoch_times', [])
        max_memory = ckpt.get('max_memory', 0)
        recent_val_maes = ckpt.get('recent_val_maes', [])
        print(f"{log_prefix}  Resumed from epoch {start_epoch}, best MAE={best_mae:.2f}W", flush=True)

    for epoch in range(start_epoch, n_epochs):
        model.train()
        epoch_start = time.time()

        for batch in train_loader:
            total_input, total_raw, target_raw, sample_positions, day_type = batch

            total_input = total_input.to(device)
            total_raw = total_raw.to(device)
            target_raw = target_raw.to(device)
            day_type = day_type.to(device)

            optimizer.zero_grad(set_to_none=True)

            output, _, _, _ = model(total_input, total_raw, sample_positions, day_type=day_type)
            loss = masked_mse(output, target_raw)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            mem = get_memory_usage()
            if mem > max_memory:
                max_memory = mem

        scheduler.step()

        model.eval()
        total_abs_error = 0
        total_squared_error = 0
        total_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                total_input, total_raw, target_raw, sample_positions, day_type = batch

                total_input = total_input.to(device)
                total_raw = total_raw.to(device)
                day_type = day_type.to(device)

                output, _, _, _ = model(total_input, total_raw, sample_positions, day_type=day_type)

                output = output.float().cpu().numpy()
                target = target_raw.numpy()

                valid_mask = ~np.isnan(target)
                if valid_mask.any():
                    total_samples += valid_mask.sum()
                    total_abs_error += np.sum(np.abs(output[valid_mask] - target[valid_mask]))
                    total_squared_error += np.sum((output[valid_mask] - target[valid_mask]) ** 2)

        mae = total_abs_error / total_samples
        rmse = np.sqrt(total_squared_error / total_samples)
        score = 0.6 * mae + 0.4 * rmse

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        if score < best_score:
            best_score = score
            best_mae = mae
            best_rmse = rmse
            best_epoch = epoch + 1
            if save_path:
                torch.save(model.state_dict(), save_path)

        print(f"{log_prefix}  Epoch {epoch + 1}/{n_epochs} | Val MAE: {mae:.2f}W | Val RMSE: {rmse:.2f}W | Time: {epoch_time:.1f}s", flush=True)

        recent_val_maes.append(mae)
        if len(recent_val_maes) > 4:
            recent_val_maes.pop(0)

        if ckpt_path:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_score': best_score,
                'best_mae': best_mae,
                'best_rmse': best_rmse,
                'best_epoch': best_epoch,
                'epoch_times': epoch_times,
                'n_epochs': n_epochs,
                'max_memory': max_memory,
                'recent_val_maes': recent_val_maes,
            }, ckpt_path)

        if len(recent_val_maes) == 4:
            max_recent_mae = max(recent_val_maes[:-1])
            if mae > max_recent_mae - 0.1:
                print(f"{log_prefix}  Early stopping triggered! Val MAE {mae:.2f}W > {max_recent_mae:.2f}W - 0.1", flush=True)
                break

    avg_time = np.mean(epoch_times)
    print(f"{log_prefix}  Best: MAE={best_mae:.2f}W, RMSE={best_rmse:.2f}W at epoch {best_epoch}", flush=True)

    return {
        'mae': float(best_mae),
        'rmse': float(best_rmse),
        'score': float(best_score),
        'epoch': best_epoch,
        'avg_epoch_time': float(avg_time),
        'max_memory_mb': float(max_memory),
        'epoch_times': [float(t) for t in epoch_times]
    }


def evaluate_model(model, test_loader, device, n_appliances=N_APPLIANCES):
    model.eval()

    app_abs_error = np.zeros(n_appliances)
    app_squared_error = np.zeros(n_appliances)
    total_samples = 0
    test_start = time.time()

    with torch.no_grad():
        for batch in test_loader:
            total_input, total_raw, target_raw, sample_positions, day_type = batch

            total_input = total_input.to(device)
            total_raw = total_raw.to(device)
            day_type = day_type.to(device)

            output, _, _, _ = model(total_input, total_raw, sample_positions, day_type=day_type)

            output = output.float().cpu().numpy()
            target = target_raw.numpy()

            total_samples += output.shape[0] * output.shape[1]

            for i in range(n_appliances):
                valid = ~np.isnan(target[:, :, i])
                if valid.any():
                    app_abs_error[i] += np.sum(np.abs(output[:, :, i][valid] - target[:, :, i][valid]))
                    app_squared_error[i] += np.sum((output[:, :, i][valid] - target[:, :, i][valid]) ** 2)

    test_time = time.time() - test_start

    app_mae = app_abs_error / total_samples
    app_rmse = np.sqrt(app_squared_error / total_samples)
    total_mae = np.mean(app_mae)
    total_rmse = np.sqrt(np.mean(app_squared_error / total_samples))

    return {
        'total_mae': float(total_mae),
        'total_rmse': float(total_rmse),
        'app_mae': app_mae.tolist(),
        'app_rmse': app_rmse.tolist(),
        'test_time': float(test_time),
        'test_samples': int(total_samples)
    }


def main(data_path=DATA_PATH, appliance_names=None, n_epochs=40, lr=1e-4,
         batch_size=128, train_weeks=8, ckpt_path=None, prefix="[UniNILM] ", force_train=False):
    appliance_names = appliance_names or APPLIANCE_NAMES
    n_appliances = len(appliance_names)
    train_size = val_size = 1440 * 7 * train_weeks

    print(f"{prefix}" + "=" * 70, flush=True)
    print(f"{prefix}UniNILM Training - Unified Data Split", flush=True)
    print(f"{prefix}Train: 0-{train_size}, Val: {train_size}-{train_size+val_size}, Test: rest", flush=True)
    print(f"{prefix}" + "=" * 70, flush=True)

    os.makedirs(RESULT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"{prefix}Device: {device}", flush=True)

    train_ds = NILMDataset(data_path, seq_length=SEQ_LENGTH, split='train', train_size=train_size,
                           val_size=val_size, appliance_columns=appliance_names)
    val_ds = NILMDataset(data_path, seq_length=SEQ_LENGTH, split='val', train_size=train_size,
                         val_size=val_size, appliance_columns=appliance_names)
    test_ds = NILMDataset(data_path, seq_length=SEQ_LENGTH, split='test', train_size=train_size,
                          val_size=val_size, appliance_columns=appliance_names)

    num_workers = 4 if os.name != 'nt' else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    save_path = ckpt_path or os.path.join(RESULT_DIR, 'best_UniNILM.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if force_train:
        for path in (save_path, save_path.replace('.pt', '_ckpt.pt')):
            if os.path.exists(path):
                os.remove(path)

    model = UniNILM(n_appliances=n_appliances).to(device)
    total_params = sum(p.numel() for p in model.parameters())

    result = train_model(model, train_loader, val_loader, n_epochs, lr, device,
                         save_path, log_prefix=prefix)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    eval_result = evaluate_model(model, test_loader, device, n_appliances=n_appliances)

    print(f"\n{prefix}" + "=" * 70, flush=True)
    print(f"{prefix}RESULTS SUMMARY", flush=True)
    print(f"{prefix}" + "=" * 70, flush=True)
    print(f"{prefix}{'Method':<18} {'MAE(W)':>10} {'RMSE(W)':>10} {'Params':>10} {'AvgTime(s)':>12} {'TestTime(s)':>12}", flush=True)
    print(f"{prefix}" + "-" * 72, flush=True)
    print(f"{prefix}{'UniNILM':<18} {eval_result['total_mae']:>10.2f} {eval_result['total_rmse']:>10.2f} "
          f"{total_params:>10} {result['avg_epoch_time']:>12.1f} {eval_result['test_time']:>12.1f}", flush=True)

    print(f"\n{prefix}Per-Appliance Results:", flush=True)
    print(f"{prefix}{'Method':<18} " + " ".join([f"{name:>8}" for name in appliance_names]), flush=True)
    print(f"{prefix}" + "-" * 86, flush=True)
    print(f"{prefix}{'UniNILM':<18} " + " ".join([f"{mae:>8.2f}" for mae in eval_result['app_mae']]), flush=True)

    all_results = {
        'UniNILM': {
            'total_mae': eval_result['total_mae'],
            'total_rmse': eval_result['total_rmse'],
            'app_mae': eval_result['app_mae'],
            'app_rmse': eval_result['app_rmse'],
            'avg_epoch_time': result['avg_epoch_time'],
            'max_memory_mb': result['max_memory_mb'],
            'test_time': eval_result['test_time'],
            'params': int(total_params),
        }
    }

    results_file = os.path.join(RESULT_DIR, 'uninilm_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{prefix}Results saved to {results_file}", flush=True)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='UniNILM training and evaluation')
    parser.add_argument('--data', type=str, default=DATA_PATH,
                        help='Aligned CSV (AMPds2 by default; UKDALE files use the same layout)')
    parser.add_argument('--appliances', nargs='+', default=None,
                        help='Target appliance columns in the CSV')
    parser.add_argument('--epochs', type=int, default=40,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size')
    parser.add_argument('--train-weeks', type=int, default=8,
                        help='Length of the training (and validation) split in weeks')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='Checkpoint path (default: trained_models/best_UniNILM.pt)')
    parser.add_argument('--prefix', type=str, default='[UniNILM] ',
                        help='Log prefix')
    parser.add_argument('--force-train', action='store_true',
                        help='Discard existing checkpoints and train from scratch')
    args = parser.parse_args()

    try:
        results = main(data_path=args.data, appliance_names=args.appliances, n_epochs=args.epochs,
                       lr=args.lr, batch_size=args.batch_size, train_weeks=args.train_weeks,
                       ckpt_path=args.ckpt, prefix=args.prefix, force_train=args.force_train)
        print(f"\n{args.prefix}Training and evaluation completed!", flush=True)
    except Exception as e:
        print(f"\n{args.prefix}Experiment failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
