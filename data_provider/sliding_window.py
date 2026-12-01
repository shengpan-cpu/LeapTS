from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Type

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from utils import time_features


@dataclass
class SeriesStats:
    """Store the training mean and scale for conversion back to original units."""

    mean: np.ndarray
    std: np.ndarray

    def as_torch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = torch.from_numpy(self.mean).to(device=device, dtype=torch.float32)
        std = torch.from_numpy(self.std).to(device=device, dtype=torch.float32)
        return mean, std


class _BaseDataset(Dataset):
    """Expose aligned history, label, and calendar windows for a dataset split."""

    def __init__(
        self,
        root_path: str,
        data_path: str,
        flag: str,
        size: Tuple[int, int, int],
        features: str,
        target: str,
        scale: bool,
        freq: str,
    ) -> None:
        assert flag in {"train", "val", "test"}
        self.root_path = Path(root_path)
        self.data_path = data_path
        self.seq_len, self.label_len, self.pred_len = size
        self.features = features
        self.target = target
        self.scale = scale
        self.freq = freq
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]
        self.scaler = StandardScaler()
        self._read_data()

    def _read_data(self) -> None:
        raise NotImplementedError

    def __getitem__(self, index: int):
        s_begin = index
        s_end = s_begin + self.seq_len
        # Only the final pred_len entries are targets. Earlier entries overlap the input.
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = torch.from_numpy(self.data_x[s_begin:s_end]).float()
        seq_y = torch.from_numpy(self.data_y[r_begin:r_end]).float()
        seq_x_mark = torch.from_numpy(self.data_stamp[s_begin:s_end]).float()
        seq_y_mark = torch.from_numpy(self.data_stamp[r_begin:r_end]).float()
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self) -> int:
        return len(self.data_x) - self.seq_len - self.pred_len + 1


class DatasetETTHour(_BaseDataset):
    """Load hourly ETT data with fixed splits and calendar features."""

    def _read_data(self) -> None:
        df_raw = pd.read_csv(self.root_path / self.data_path)

        # Both ETT loaders use fixed 30-day months with a 12/4/4 train/val/test split.
        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features in {"M", "MS"}:
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        else:
            df_data = df_raw[[self.target]]

        if self.scale:
            # Learn the scaling statistics on the training interval and apply them to each split.
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[["date"]][border1:border2]
        df_stamp["date"] = pd.to_datetime(df_stamp.date)
        df_stamp["month"] = df_stamp.date.apply(lambda row: row.month)
        df_stamp["day"] = df_stamp.date.apply(lambda row: row.day)
        df_stamp["weekday"] = df_stamp.date.apply(lambda row: row.weekday())
        df_stamp["hour"] = df_stamp.date.apply(lambda row: row.hour)
        data_stamp = df_stamp.drop(columns=["date"]).values

        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = data[border1:border2].astype(np.float32)
        self.data_stamp = data_stamp.astype(np.float32)


class DatasetETTMinute(_BaseDataset):
    """Load 15-minute ETT data with fixed splits and quarter-hour calendar features."""

    def _read_data(self) -> None:
        df_raw = pd.read_csv(self.root_path / self.data_path)

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features in {"M", "MS"}:
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        else:
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[["date"]][border1:border2]
        df_stamp["date"] = pd.to_datetime(df_stamp.date)
        df_stamp["month"] = df_stamp.date.apply(lambda row: row.month)
        df_stamp["day"] = df_stamp.date.apply(lambda row: row.day)
        df_stamp["weekday"] = df_stamp.date.apply(lambda row: row.weekday())
        df_stamp["hour"] = df_stamp.date.apply(lambda row: row.hour)
        df_stamp["minute"] = df_stamp.date.apply(lambda row: row.minute)
        df_stamp["minute"] = df_stamp.minute.map(lambda x: x // 15)
        data_stamp = df_stamp.drop(columns=["date"]).values

        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = data[border1:border2].astype(np.float32)
        self.data_stamp = data_stamp.astype(np.float32)


class DatasetCustom(_BaseDataset):
    """Load benchmark CSV data using chronological 70/10/20 splits."""

    def _read_data(self) -> None:
        df_raw = pd.read_csv(self.root_path / self.data_path)

        cols = list(df_raw.columns)
        if "date" not in cols:
            raise ValueError("Expected a 'date' column in CSV data.")
        target = self.target
        if target not in cols:
            non_date_cols = [c for c in cols if c != "date"]
            if not non_date_cols:
                raise ValueError("No feature columns found in CSV data.")
            target = non_date_cols[-1]
            self.target = target
        cols.remove(target)
        cols.remove("date")
        df_raw = df_raw[["date"] + cols + [target]]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_val = len(df_raw) - num_train - num_test
        # Include preceding history so validation and test targets start at their split boundaries.
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features in {"M", "MS"}:
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        else:
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[["date"]][border1:border2]
        df_stamp["date"] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(pd.to_datetime(df_stamp["date"].values), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = data[border1:border2].astype(np.float32)
        self.data_stamp = data_stamp.astype(np.float32)


class DatasetPemsNPZ(_BaseDataset):
    """Load traffic sensor values from NPZ and generate regular timestamps."""

    TRAIN_RATIO = 0.7
    TEST_RATIO = 0.2

    def _read_data(self) -> None:
        npz_path = self.root_path / self.data_path
        npz = np.load(npz_path)
        if "data" not in npz:
            raise ValueError(f"Expected key 'data' in npz file: {npz_path}")
        data = npz["data"]
        if data.ndim == 3:
            # PEMS04 keeps channel 0. Other PEMS inputs flatten sensors and channels together.
            stem = Path(self.data_path).stem.lower()
            if stem == "pems04":
                data = data[:, :, 0]
            else:
                data = data.reshape(data.shape[0], -1)
        elif data.ndim != 2:
            raise ValueError(f"Unsupported PEMS data shape: {data.shape}")

        num_train = int(len(data) * self.TRAIN_RATIO)
        num_test = int(len(data) * self.TEST_RATIO)
        num_val = len(data) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(data) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, len(data)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.scale:
            train_data = data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data)
            data = self.scaler.transform(data)

        dates = pd.date_range("2000-01-01", periods=len(data), freq=self.freq)
        data_stamp = time_features(dates, freq=self.freq).transpose(1, 0)

        self.data_x = data[border1:border2].astype(np.float32)
        self.data_y = data[border1:border2].astype(np.float32)
        self.data_stamp = data_stamp[border1:border2].astype(np.float32)


DATASETS: Dict[str, Type[_BaseDataset]] = {
    "etth1": DatasetETTHour,
    "etth2": DatasetETTHour,
    "ettm1": DatasetETTMinute,
    "ettm2": DatasetETTMinute,
    "electricity": DatasetCustom,
    "exchange_rate": DatasetCustom,
    "national_illness": DatasetCustom,
    "weather": DatasetCustom,
    "sp500": DatasetCustom,
    "covid": DatasetCustom,
    "wiki_mini": DatasetCustom,
    "pems04": DatasetPemsNPZ,
    "pems07": DatasetPemsNPZ,
}


def create_dataloaders(
    root_path: str,
    data_path: str,
    data_name: str,
    seq_len: int,
    label_len: int,
    pred_len: int,
    features: str,
    target: str,
    freq: str,
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, SeriesStats]:
    data_key = data_name.lower()
    if data_key not in DATASETS:
        supported = ", ".join(sorted(DATASETS))
        raise ValueError(f"Unsupported dataset '{data_name}'. Supported datasets: {supported}")
    dataset_cls = DATASETS[data_key]
    size = (seq_len, label_len, pred_len)

    train_set = dataset_cls(root_path, data_path, "train", size, features, target, True, freq)
    val_set = dataset_cls(root_path, data_path, "val", size, features, target, True, freq)
    test_set = dataset_cls(root_path, data_path, "test", size, features, target, True, freq)

    mean = train_set.scaler.mean_.astype(np.float32)
    std = train_set.scaler.scale_.astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    stats = SeriesStats(mean=mean, std=std)

    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_set, shuffle=True, drop_last=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **loader_args)
    return train_loader, val_loader, test_loader, stats


__all__ = ["SeriesStats", "create_dataloaders"]
