from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from utils.image_preprocess_lsjepa import decode_rgb_png, prepare_libero_rgb_uint8


class LiberoJEPAProprioActionDataset(Dataset):
    def __init__(self, dataset_dir, camera_names, image_size=(224, 224),
                 action_chunk_size=8, data_mode="clean",
                 hdf5_cache_size=8, use_proprio=True, depth_root=None,
                 agent_camera=None, agent_depth_root=None, prev_frame_offset=0):
        self.dataset_dir = Path(dataset_dir)
        # Two-frame temporal prior (ours): optional previous observation at
        # anchor - prev_frame_offset. 0 disables (single-frame models).
        self.prev_frame_offset = int(prev_frame_offset)
        if self.prev_frame_offset < 0:
            raise ValueError("prev_frame_offset must be >= 0")
        self.camera_names = tuple(camera_names)
        # Cross-view fusion (ours): optional second camera (agentview) stream.
        self.agent_camera = agent_camera
        self.image_size = tuple(image_size)
        self.action_chunk_size = action_chunk_size
        self.hdf5_cache_size = hdf5_cache_size
        self.use_proprio = use_proprio
        self.file_cache = OrderedDict()
        self.episodes = []
        self.task_names = []
        self.task_to_id = {}

        split_name = f"demo_{data_mode}"
        task_dirs = sorted(path for path in self.dataset_dir.iterdir() if path.is_dir())
        for task_dir in task_dirs:
            files = sorted((task_dir / split_name / "data").glob("*.hdf5"))
            if not files:
                continue
            task_id = len(self.task_names)
            self.task_names.append(task_dir.name)
            self.task_to_id[task_dir.name] = task_id
            for path in files:
                with h5py.File(path, "r") as file:
                    length = file["action"].shape[0]
                if length >= 2:
                    self.episodes.append((path, task_id, length))

        if not self.episodes:
            raise ValueError(f"No episodes found under {self.dataset_dir}")
        lengths = np.array([episode[2] for episode in self.episodes], dtype=np.int64)
        self.episode_ends = np.cumsum(lengths)
        self.episode_starts = self.episode_ends - lengths

        # Optional metric depth companion (3D branch): mirror hdf5 tree.
        self.depth_root = Path(depth_root) if depth_root else None
        self.depth_cache = OrderedDict()
        self.depth_map = None
        if self.depth_root is not None:
            self.depth_map = {}
            missing = []
            base = self.dataset_dir.resolve()
            for path, _, _ in self.episodes:
                rel = Path(path).resolve().relative_to(base)
                dpath = self.depth_root / rel
                self.depth_map[str(path)] = dpath
                if not dpath.is_file():
                    missing.append(str(dpath))
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} depth files, e.g. {missing[0]}"
                )

        # Optional agentview METRIC depth companion (cross-view 3D fusion, ours).
        self.agent_depth_root = Path(agent_depth_root) if agent_depth_root else None
        self.agent_depth_cache = OrderedDict()
        self.agent_depth_map = None
        if self.agent_depth_root is not None:
            self.agent_depth_map = {}
            missing = []
            base = self.dataset_dir.resolve()
            for path, _, _ in self.episodes:
                rel = Path(path).resolve().relative_to(base)
                dpath = self.agent_depth_root / rel
                self.agent_depth_map[str(path)] = dpath
                if not dpath.is_file():
                    missing.append(str(dpath))
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} agent depth files, e.g. {missing[0]}"
                )

    def __len__(self):
        return int(self.episode_ends[-1])

    def _locate(self, index):
        episode_index = int(np.searchsorted(self.episode_ends, index, side="right"))
        anchor = index - int(self.episode_starts[episode_index])
        return self.episodes[episode_index], anchor

    @staticmethod
    def _read_indices(dataset, indices):
        unique, inverse = np.unique(np.asarray(indices, dtype=np.int64), return_inverse=True)
        return dataset[unique][inverse]

    def _read_image(self, file, camera, index):
        buffer = file["observation"][camera]["rgb"][index]
        if isinstance(buffer, np.ndarray) and buffer.ndim == 3:
            if buffer.dtype != np.uint8 or buffer.shape[2] != 3:
                raise ValueError(f"Expected HWC uint8 RGB image, got {buffer.shape} {buffer.dtype}")
            rgb = buffer
        else:
            rgb = decode_rgb_png(buffer)
        return prepare_libero_rgb_uint8(rgb, camera, self.image_size)

    def _get_file(self, path):
        if self.hdf5_cache_size <= 0:
            return h5py.File(path, "r")
        if path in self.file_cache:
            self.file_cache.move_to_end(path)
            return self.file_cache[path]
        file = h5py.File(path, "r")
        self.file_cache[path] = file
        if len(self.file_cache) > self.hdf5_cache_size:
            _, oldest = self.file_cache.popitem(last=False)
            oldest.close()
        return file

    def _get_depth_file(self, path):
        if self.hdf5_cache_size <= 0:
            return h5py.File(path, "r")
        if path in self.depth_cache:
            self.depth_cache.move_to_end(path)
            return self.depth_cache[path]
        file = h5py.File(path, "r")
        self.depth_cache[path] = file
        if len(self.depth_cache) > self.hdf5_cache_size:
            _, oldest = self.depth_cache.popitem(last=False)
            oldest.close()
        return file

    def _get_agent_depth_file(self, path):
        if self.hdf5_cache_size <= 0:
            return h5py.File(path, "r")
        if path in self.agent_depth_cache:
            self.agent_depth_cache.move_to_end(path)
            return self.agent_depth_cache[path]
        file = h5py.File(path, "r")
        self.agent_depth_cache[path] = file
        if len(self.agent_depth_cache) > self.hdf5_cache_size:
            _, oldest = self.agent_depth_cache.popitem(last=False)
            oldest.close()
        return file

    def close(self):
        for file in self.file_cache.values():
            file.close()
        self.file_cache.clear()
        for file in self.depth_cache.values():
            file.close()
        self.depth_cache.clear()
        for file in self.agent_depth_cache.values():
            file.close()
        self.agent_depth_cache.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _action_indices(self, anchor, length):
        indices = np.arange(anchor, anchor + self.action_chunk_size)
        mask = indices < length
        return np.clip(indices, 0, length - 1), mask

    def __getitem__(self, index):
        (path, task_id, length), anchor = self._locate(index)
        action_indices, action_mask = self._action_indices(anchor, length)
        next_indices, next_mask = self._action_indices(
            anchor + self.action_chunk_size, length
        )
        future_anchor = min(anchor + self.action_chunk_size, length - 1)
        future_observation_mask = anchor + self.action_chunk_size < length
        file = self._get_file(path)

        actions = self._read_indices(file["action"], action_indices).astype(np.float32)
        next_actions = self._read_indices(file["action"], next_indices).astype(np.float32)
        actions *= action_mask[:, None].astype(np.float32)
        next_actions *= next_mask[:, None].astype(np.float32)
        poses = {}
        if self.use_proprio:
            proprio = file["proprio"]
            for key, frame in (("state", anchor), ("future_state", future_anchor)):
                poses[key] = torch.from_numpy(proprio[frame, :7].astype(np.float32)).unsqueeze(0)
        pixel_values = np.stack([
            self._read_image(file, camera, anchor) for camera in self.camera_names
        ])
        future_pixel_values = np.stack([
            self._read_image(file, camera, future_anchor) for camera in self.camera_names
        ])
        # Goal-conditioned intent supervision: the episode's terminal
        # observation is used only as the teacher target at training time.
        goal_anchor = length - 1
        goal_pixel_values = np.stack([
            self._read_image(file, camera, goal_anchor) for camera in self.camera_names
        ])
        sample = {
            "pixel_values": torch.from_numpy(pixel_values),
            "future_pixel_values": torch.from_numpy(future_pixel_values),
            "goal_pixel_values": torch.from_numpy(goal_pixel_values),
            "future_observation_mask": torch.tensor(future_observation_mask, dtype=torch.bool),
            **poses,
            "action_sequence": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
            "next_action_sequence": torch.from_numpy(next_actions),
            "next_action_mask": torch.from_numpy(next_mask),
            "task_id": torch.tensor(task_id, dtype=torch.long),
        }
        if self.agent_camera:
            agent_image = self._read_image(file, self.agent_camera, anchor)
            sample["agent_pixel_values"] = torch.from_numpy(agent_image)
        if self.agent_depth_map is not None:
            adfile = self._get_agent_depth_file(self.agent_depth_map[str(path)])
            agent_depth = np.asarray(adfile["depth"][anchor], dtype=np.float16)
            sample["agent_depth"] = torch.from_numpy(agent_depth).unsqueeze(0)
            if self.hdf5_cache_size <= 0:
                adfile.close()
        if self.prev_frame_offset > 0:
            # Two-frame temporal prior: z_{t-k} companion of the anchor frame.
            # k = prev_frame_offset (default 9 = deployment decision stride).
            prev_anchor = max(anchor - self.prev_frame_offset, 0)
            sample["prev_pixel_values"] = torch.from_numpy(np.stack([
                self._read_image(file, camera, prev_anchor) for camera in self.camera_names
            ]))
            if self.agent_camera:
                sample["prev_agent_pixel_values"] = torch.from_numpy(
                    self._read_image(file, self.agent_camera, prev_anchor)
                )
            if self.agent_depth_map is not None:
                adfile = self._get_agent_depth_file(self.agent_depth_map[str(path)])
                prev_agent_depth = np.asarray(adfile["depth"][prev_anchor], dtype=np.float16)
                sample["prev_agent_depth"] = torch.from_numpy(prev_agent_depth).unsqueeze(0)
                if self.hdf5_cache_size <= 0:
                    adfile.close()
            if self.depth_map is not None:
                dfile = self._get_depth_file(self.depth_map[str(path)])
                prev_depth = np.asarray(dfile["depth"][prev_anchor], dtype=np.float16)
                sample["prev_depth"] = torch.from_numpy(prev_depth).unsqueeze(0)
                if self.hdf5_cache_size <= 0:
                    dfile.close()
            if self.use_proprio:
                sample["prev_state"] = torch.from_numpy(
                    file["proprio"][prev_anchor, :7].astype(np.float32)
                ).unsqueeze(0)
        if self.depth_map is not None:
            dfile = self._get_depth_file(self.depth_map[str(path)])
            depth = np.asarray(dfile["depth"][anchor], dtype=np.float16)
            future_depth = np.asarray(dfile["depth"][future_anchor], dtype=np.float16)
            sample["depth"] = torch.from_numpy(depth).unsqueeze(0)
            sample["future_depth"] = torch.from_numpy(future_depth).unsqueeze(0)
            goal_depth = np.asarray(dfile["depth"][goal_anchor], dtype=np.float16)
            sample["goal_depth"] = torch.from_numpy(goal_depth).unsqueeze(0)
            if self.hdf5_cache_size <= 0:
                dfile.close()
        if self.hdf5_cache_size <= 0:
            file.close()
        return sample


class LiberoJointJEPAProprioDataset(Dataset):
    def __init__(self, dataset_dirs, task_suites, camera_names, image_size=(224, 224),
                 action_chunk_size=8, data_mode="clean", hdf5_cache_size=8, use_proprio=True,
                 suite_repeat=None, depth_root=None, agent_camera=None,
                 agent_depth_root=None, prev_frame_offset=0):
        self.task_suites = tuple(task_suites)
        self.prev_frame_offset = int(prev_frame_offset)
        self.datasets = []
        self.task_names = []
        self.task_to_id = {}
        self.episodes = []
        self.depth_root = Path(depth_root) if depth_root else None
        self.agent_depth_root = (
            Path(agent_depth_root) if agent_depth_root else None
        )
        for suite in self.task_suites:
            suite_depth_root = None
            if self.depth_root is not None:
                suite_depth_root = str(self.depth_root / Path(dataset_dirs[suite]).name)
            suite_agent_depth_root = None
            if self.agent_depth_root is not None:
                suite_agent_depth_root = str(
                    self.agent_depth_root / Path(dataset_dirs[suite]).name
                )
            dataset = LiberoJEPAProprioActionDataset(
                dataset_dir=dataset_dirs[suite],
                camera_names=camera_names,
                image_size=image_size,
                action_chunk_size=action_chunk_size,
                data_mode=data_mode,
                hdf5_cache_size=hdf5_cache_size,
                use_proprio=use_proprio,
                depth_root=suite_depth_root,
                agent_camera=agent_camera,
                agent_depth_root=suite_agent_depth_root,
                prev_frame_offset=prev_frame_offset,
            )
            local_to_global = {}
            for local_id, task_name in enumerate(dataset.task_names):
                if task_name in self.task_to_id:
                    raise ValueError(f"Duplicate task name across suites: {task_name}")
                global_id = len(self.task_names)
                self.task_names.append(task_name)
                self.task_to_id[task_name] = global_id
                local_to_global[local_id] = global_id
            for path, local_id, length in dataset.episodes:
                self.episodes.append((path, local_to_global[local_id], length))
            self.datasets.append(dataset)
        # Optional suite-level oversampling: repeat a suite's frame blocks k times so that
        # harder suites receive a larger share of mini-batches (hard-suite balancing).
        repeat_cfg = dict(suite_repeat or {})
        self.block_suites = []
        block_lengths = []
        for suite_index, dataset in enumerate(self.datasets):
            reps = int(repeat_cfg.get(self.task_suites[suite_index], 1))
            reps = max(1, reps)
            for _ in range(reps):
                self.block_suites.append(suite_index)
                block_lengths.append(len(dataset))
        self.block_lengths = block_lengths
        self.cumulative_sizes = np.cumsum(block_lengths)

    def __len__(self):
        return int(self.cumulative_sizes[-1])

    def __getitem__(self, index):
        block_index = int(np.searchsorted(self.cumulative_sizes, index, side="right"))
        suite_index = self.block_suites[block_index]
        previous_size = 0 if block_index == 0 else int(self.cumulative_sizes[block_index - 1])
        dataset = self.datasets[suite_index]
        local_index = (index - previous_size) % len(dataset)
        sample = dataset[local_index]
        local_task_id = int(sample["task_id"])
        task_name = dataset.task_names[local_task_id]
        sample["task_id"] = torch.tensor(self.task_to_id[task_name], dtype=torch.long)
        return sample

    def close(self):
        for dataset in self.datasets:
            dataset.close()


def create_jepa_dataset(config):
    return LiberoJointJEPAProprioDataset(
        dataset_dirs=config.dataset.dataset_dirs,
        task_suites=list(config.dataset.task_suites),
        camera_names=list(config.dataset.camera_names),
        image_size=tuple(config.dataset.image_size),
        action_chunk_size=config.common.action_chunk_size,
        data_mode=config.dataset.data_mode,
        use_proprio=config.model.use_proprio,
        hdf5_cache_size=config.system.get("hdf5_cache_size", 8),
        suite_repeat=config.dataset.get("suite_repeat", None),
        depth_root=config.dataset.get("depth_root", None),
        agent_camera=config.dataset.get("agent_camera", None),
        agent_depth_root=config.dataset.get("agent_depth_root", None),
        prev_frame_offset=int(config.dataset.get("prev_frame_offset", 0) or 0),
    )


def collate_fn(batch):
    return default_collate(batch)


__all__ = ["LiberoJointJEPAProprioDataset", "collate_fn", "create_jepa_dataset"]
