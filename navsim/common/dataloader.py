from __future__ import annotations

from typing import Any, Dict, List
from pathlib import Path

from tqdm import tqdm
import pickle
import lzma

from navsim.common.dataclasses import AgentInput, Scene, SceneFilter, SensorConfig
from navsim.planning.metric_caching.metric_cache import MetricCache
import numpy as np
from pyquaternion import Quaternion


def get_global_location_from_frame(frame_dict: Dict[str, Any]) -> np.ndarray:
    """
    Extract global location (x, y, yaw) from a frame dictionary.
    
    This function extracts the global ego pose from a frame dict, following the same
    pattern as Scene._build_ego_status(). The global location is returned as [x, y, yaw].
    
    :param frame_dict: Frame dictionary containing 'ego2global_translation' and 'ego2global_rotation'
    :return: numpy array of shape (3,) containing [x, y, yaw] in global coordinates
    """
    ego_translation = frame_dict["ego2global_translation"]
    ego_quaternion = Quaternion(*frame_dict["ego2global_rotation"])
    global_ego_pose = np.array(
        [ego_translation[0], ego_translation[1], ego_quaternion.yaw_pitch_roll[0]],
        dtype=np.float64,
    )
    return global_ego_pose


def filter_scenes(data_path: Path, scene_filter: SceneFilter) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load a set of scenes from dataset, while applying scene filter configuration.
    :param data_path: root directory of log folder
    :param scene_filter: scene filtering configuration class
    :return: dictionary of raw logs format
    """

    def split_list(input_list: List[Any], num_frames: int, frame_interval: int) -> List[List[Any]]:
        """Helper function to split frame list according to sampling specification."""
        return [input_list[i : i + num_frames] for i in range(0, len(input_list), frame_interval)]

    filtered_scenes: Dict[str, Scene] = {}
    stop_loading: bool = False

    # filter logs
    log_files = list(data_path.iterdir())
    if scene_filter.log_names is not None:
        log_files = [log_file for log_file in log_files if log_file.name.replace(".pkl", "") in scene_filter.log_names]

    if scene_filter.tokens is not None:
        filter_tokens = True
        tokens = set(scene_filter.tokens)
    else:
        filter_tokens = False
    
    if scene_filter.roadblock_id is not None:
        filter_roadblock_id = True
        roadblock_id = scene_filter.roadblock_id
    else:
        filter_roadblock_id = False

    filter_global_pose = (
        scene_filter.start_global_ego_pose is not None
        and scene_filter.end_global_ego_pose is not None
    )
    if filter_global_pose:
        start_pose = np.asarray(scene_filter.start_global_ego_pose)
        end_pose = np.asarray(scene_filter.end_global_ego_pose)
        x_min, x_max = min(start_pose[0], end_pose[0]), max(start_pose[0], end_pose[0])
        y_min, y_max = min(start_pose[1], end_pose[1]), max(start_pose[1], end_pose[1])
        margin_x = scene_filter.global_pose_margin_x_m
        margin_y = scene_filter.global_pose_margin_y_m
        if margin_x is None:
            margin_x = float(scene_filter.global_pose_margin_m or 0.0)
        if margin_y is None:
            margin_y = float(scene_filter.global_pose_margin_m or 0.0)
        if margin_x > 0:
            x_min -= margin_x
            x_max += margin_x
        if margin_y > 0:
            y_min -= margin_y
            y_max += margin_y
        print(f'Global pose box: [{x_min}, {x_max}], [{y_min}, {y_max}]')

    filter_traffic_light = scene_filter.has_traffic_light
    
    short_frame_count = 0
    no_route_count = 0
    token_not_in_tokens_count = 0
    non_roadblock_tokens_count = 0
    outside_global_pose_count = 0
    no_image_path_tokens_count = 0
    
    for log_pickle_path in tqdm(log_files, desc="Loading logs"):

        scene_dict_list = pickle.load(open(log_pickle_path, "rb"))
        for frame_list in split_list(scene_dict_list, scene_filter.num_frames, scene_filter.frame_interval):
            # Filter scenes which are too short
            if len(frame_list) < scene_filter.num_frames:
                short_frame_count += 1
                continue

            # Filter scenes with no route
            if scene_filter.has_route and len(frame_list[scene_filter.num_history_frames - 1]["roadblock_ids"]) == 0:
                no_route_count += 1
                continue

            # Filter by Roadblock
            if filter_roadblock_id:
                # get this scenario's roadblock ID
                # this is the 4th frame, roadblock_id[0]
                cur_roadblock_id = frame_list[scene_filter.num_history_frames - 1]['roadblock_ids'][0]
                if cur_roadblock_id != roadblock_id:
                    non_roadblock_tokens_count += 1
                    continue
            
            # Filter by token
            token = frame_list[scene_filter.num_history_frames - 1]["token"]
            
            if filter_tokens and token not in tokens:
                token_not_in_tokens_count += 1
                continue

            # Filter by global ego pose (inclusive box: [x_min,x_max], [y_min,y_max])
            if filter_global_pose:
                current_frame = frame_list[scene_filter.num_history_frames - 1]
                global_pose = get_global_location_from_frame(current_frame)
                x, y = global_pose[0], global_pose[1]
                print(f'Token: {token}, Global pose: {global_pose}')
                if not (x_min <= x <= x_max and y_min <= y <= y_max):
                    outside_global_pose_count += 1
                    continue
            # Filter by if frame has traffic light
            if filter_traffic_light and len(frame_list[scene_filter.num_history_frames - 1]['traffic_lights']) == 0:
                continue
            filtered_scenes[token] = frame_list

            if (scene_filter.max_scenes is not None) and (len(filtered_scenes) >= scene_filter.max_scenes):
                stop_loading = True
                break
            

        if stop_loading:
            break

    print(f'Short frame count: {short_frame_count}')
    print(f'No route count: {no_route_count}')
    print(f'Token not in tokens count: {token_not_in_tokens_count}')
    print(f'Token not in roadblock count: {non_roadblock_tokens_count}')
    print(f'Outside global pose box count: {outside_global_pose_count}')
    print(f'No image path tokens count: {no_image_path_tokens_count}')
    print(f'Total filtered scenes: {len(filtered_scenes)}')
    return filtered_scenes


class SceneLoader:
    """Simple data loader of scenes from logs."""

    def __init__(
        self,
        data_path: Path,
        sensor_blobs_path: Path,
        scene_filter: SceneFilter,
        sensor_config: SensorConfig = SensorConfig.build_no_sensors(),
        load_image_path: bool = False
    ):
        """
        Initializes the scene data loader.
        :param data_path: root directory of log folder
        :param sensor_blobs_path: root directory of sensor data
        :param scene_filter: dataclass for scene filtering specification
        :param sensor_config: dataclass for sensor loading specification, defaults to no sensors
        """

        self.scene_frames_dicts = filter_scenes(data_path, scene_filter)
        self._sensor_blobs_path = sensor_blobs_path
        self._scene_filter = scene_filter
        self._sensor_config = sensor_config
        self.load_image_path = load_image_path
        
        self.token_to_log_file: Dict[str, str] = {}
        self._build_token_to_log_file()  # 构建 token_to_log_file 字典

    def _build_token_to_log_file(self):
        """Builds the token_to_log_file dictionary."""
        for token, scene_dict_list in self.scene_frames_dicts.items():
            log_name = scene_dict_list[0]["log_name"]
            self.token_to_log_file[token] = log_name

    @property
    def tokens(self) -> List[str]:
        """
        :return: list of scene identifiers for loading.
        """
        return list(self.scene_frames_dicts.keys())

    def __len__(self) -> int:
        """
        :return: number for scenes possible to load.
        """
        return len(self.tokens)

    def __getitem__(self, idx) -> str:
        """
        :param idx: index of scene
        :return: unique scene identifier
        """
        return self.tokens[idx]

    def get_scene_from_token(self, token: str) -> Scene:
        """
        Loads scene given a scene identifier string (token).
        :param token: scene identifier string.
        :return: scene dataclass
        """
        assert token in self.tokens
        return Scene.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            num_future_frames=self._scene_filter.num_future_frames,
            sensor_config=self._sensor_config,
            load_image_path=self.load_image_path
        )

    def get_agent_input_from_token(self, token: str) -> AgentInput:
        """
        Loads agent input given a scene identifier string (token).
        :param token: scene identifier string.
        :return: agent input dataclass
        """
        assert token in self.tokens
        return AgentInput.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            sensor_config=self._sensor_config,
            load_image_path=self.load_image_path
        )

    def get_tokens_list_per_log(self) -> Dict[str, List[str]]:
        """
        Collect tokens for each logs file given filtering.
        :return: dictionary of logs names and tokens
        """
        # generate a dict that contains a list of tokens for each log-name
        tokens_per_logs: Dict[str, List[str]] = {}
        for token, scene_dict_list in self.scene_frames_dicts.items():
            log_name = scene_dict_list[0]["log_name"]
            if tokens_per_logs.get(log_name):
                tokens_per_logs[log_name].append(token)
            else:
                tokens_per_logs.update({log_name: [token]})
        return tokens_per_logs


class MetricCacheLoader:
    """Simple dataloader for metric cache."""

    def __init__(self, cache_path: Path, file_name: str = "metric_cache.pkl"):
        """
        Initializes the metric cache loader.
        :param cache_path: directory of cache folder
        :param file_name: file name of cached files, defaults to "metric_cache.pkl"
        """

        self._file_name = file_name
        self.metric_cache_paths = self._load_metric_cache_paths(cache_path)

    def _load_metric_cache_paths(self, cache_path: Path) -> Dict[str, Path]:
        """
        Helper function to load all cache file paths from folder.
        :param cache_path: directory of cache folder
        :return: dictionary of token and file path
        """
        metadata_dir = cache_path / "metadata"
        metadata_file = [file for file in metadata_dir.iterdir() if ".csv" in str(file)][0]
        with open(str(metadata_file), "r") as f:
            cache_paths = f.read().splitlines()[1:]
        
        metric_cache_dict = {}
        for old_path_str in cache_paths:
            old_path = Path(old_path_str)
            # Path structure: {old_cache_root}/{log_name}/{scenario_type}/{token}/metric_cache.pkl
            # Extract token from path (second-to-last component before filename)
            token = old_path.parts[-2]
            
            # Check if the old absolute path exists
            if old_path.exists():
                # Use the original path if it exists
                metric_cache_dict[token] = old_path
            else:
                # Reconstruct path relative to new cache_path
                # Path structure: {cache_path}/{log_name}/{scenario_type}/{token}/metric_cache.pkl
                if len(old_path.parts) >= 4:
                    # Extract: log_name, scenario_type, token from old path
                    # parts[-1] = metric_cache.pkl (filename)
                    # parts[-2] = token
                    # parts[-3] = scenario_type
                    # parts[-4] = log_name
                    log_name = old_path.parts[-4]
                    scenario_type = old_path.parts[-3]
                    token = old_path.parts[-2]
                    new_path = cache_path / log_name / scenario_type / token / self._file_name
                    metric_cache_dict[token] = new_path
                else:
                    # Fallback: try to find the file by searching
                    # This is less reliable
                    metric_cache_dict[token] = cache_path / "unknown" / token / self._file_name
        
        return metric_cache_dict

    @property
    def tokens(self) -> List[str]:
        """
        :return: list of scene identifiers for loading.
        """
        return list(self.metric_cache_paths.keys())

    def __len__(self):
        """
        :return: number for scenes possible to load.
        """
        return len(self.metric_cache_paths)

    def __getitem__(self, idx: int) -> MetricCache:
        """
        :param idx: index of cache to cache to load
        :return: metric cache dataclass
        """
        return self.get_from_token(self.tokens[idx])

    def get_from_token(self, token: str) -> MetricCache:
        """
        Load metric cache from scene identifier
        :param token: unique identifier of scene
        :return: metric cache dataclass
        """
        with lzma.open(self.metric_cache_paths[token], "rb") as f:
            metric_cache: MetricCache = pickle.load(f)
        return metric_cache

    def to_pickle(self, path: Path) -> None:
        """
        Dumps complete metric cache into pickle.
        :param path: directory of cache folder
        """
        full_metric_cache = {}
        for token in tqdm(self.tokens):
            full_metric_cache[token] = self.get_from_token(token)
        with open(path, "wb") as f:
            pickle.dump(full_metric_cache, f)
