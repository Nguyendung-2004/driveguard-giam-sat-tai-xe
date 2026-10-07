import cv2
import numpy as np

from common import crop_columns, crop_spec, load_manifest, manifest_path, resolve, task_dir
from paths import TASKS


def split_frame(task, split):
    frame = load_manifest(task)
    return frame[frame["split"] == split].reset_index(drop=True)


def read_crop(relative):
    image = cv2.imread(str(resolve(relative)), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(relative)
    return image


def load_split_arrays(task, crop, split, use_cache=True):
    from dgcore.preprocess import prepare_array

    spec = crop_spec(task, crop)
    cache = task_dir(task) / "cache" / f"{crop}_{split}_{spec['input_size'][0]}x{spec['input_size'][1]}.npz"
    source_mtime = manifest_path(task).stat().st_mtime
    if use_cache and cache.exists() and cache.stat().st_mtime > source_mtime:
        data = np.load(cache, allow_pickle=True)
        return {key: data[key] for key in data.files}
    frame = split_frame(task, split)
    columns = crop_columns(task, crop)
    arrays = []
    image_index = []
    for row_index, row in enumerate(frame.itertuples(index=False)):
        for column in columns:
            crop_image = read_crop(getattr(row, column))
            arrays.append(prepare_array(crop_image, spec["input_size"], spec["color"], spec["mean"], spec["std"]))
            image_index.append(row_index)
    payload = {
        "x": np.stack(arrays).astype(np.float32),
        "image_index": np.asarray(image_index, dtype=np.int64),
        "labels": frame["label_index"].to_numpy(dtype=np.int64),
        "uids": frame["uid"].to_numpy(dtype=object),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **payload)
    return payload


def aggregate_probabilities(crop_probabilities, image_index, image_count):
    totals = np.zeros((image_count, crop_probabilities.shape[1]), dtype=np.float64)
    counts = np.zeros(image_count, dtype=np.float64)
    np.add.at(totals, image_index, crop_probabilities)
    np.add.at(counts, image_index, 1.0)
    return totals / counts[:, None]


def class_names(task):
    return TASKS[task]["classes"]
