import argparse
import importlib.util
import json
import os
from os.path import abspath, join

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Normalize
from tqdm import tqdm

import config
import constants
from models.smpl import SMPL
from models.sketchBodyNet.sketch_body_net import sketch_body_net, sketch_body_net_2scale
from utils.imutils import crop


EVAL_SMPL_GT_DATASETS = {"random-mpi", "random-mpii", "random-mpi-sketch", "up-3d"}


def compute_similarity_transform(source, target):
    transposed = False
    if source.shape[0] != 3 and source.shape[0] != 2:
        source = source.T
        target = target.T
        transposed = True

    mu_source = source.mean(axis=1, keepdims=True)
    mu_target = target.mean(axis=1, keepdims=True)
    source_centered = source - mu_source
    target_centered = target - mu_target

    variance = np.sum(source_centered ** 2)
    covariance = source_centered.dot(target_centered.T)
    u, _, vh = np.linalg.svd(covariance)
    v = vh.T

    z = np.eye(u.shape[0])
    z[-1, -1] *= np.sign(np.linalg.det(u.dot(v.T)))
    rotation = v.dot(z.dot(u.T))
    scale = np.trace(rotation.dot(covariance)) / variance
    translation = mu_target - scale * rotation.dot(mu_source)
    aligned = scale * rotation.dot(source) + translation

    if transposed:
        aligned = aligned.T
    return aligned


def reconstruction_error(predicted, target):
    aligned = np.zeros_like(predicted)
    for i in range(predicted.shape[0]):
        aligned[i] = compute_similarity_transform(predicted[i], target[i])
    return np.sqrt(((aligned - target) ** 2).sum(axis=-1)).mean(axis=-1)


class SketchEvalDataset(Dataset):
    def __init__(self, dataset_name=None, split="valid", dataset_npz=None, image_dir=None, img_res=224):
        split_id = 0 if split == "valid" else 1
        if dataset_npz is None:
            if dataset_name not in config.DATASET_FILES[split_id]:
                raise KeyError("Unknown dataset '{}' in config.DATASET_FILES[{}]".format(dataset_name, split_id))
            dataset_npz = config.DATASET_FILES[split_id][dataset_name]
        if image_dir is None:
            if dataset_name not in config.DATASET_FOLDERS:
                raise KeyError("Unknown dataset '{}' in config.DATASET_FOLDERS".format(dataset_name))
            image_dir = config.DATASET_FOLDERS[dataset_name]

        self.dataset_name = dataset_name or "custom"
        self.dataset_npz = dataset_npz
        self.image_dir = image_dir
        self.img_res = img_res
        self.normalize_img = Normalize(mean=constants.IMG_NORM_MEAN, std=constants.IMG_NORM_STD)
        with np.load(dataset_npz, allow_pickle=True) as data:
            self.data = {key: data[key] for key in data.files}

        for key in ("imgname", "center", "scale"):
            if key not in self.data:
                raise KeyError("Dataset npz must contain '{}'".format(key))

        self.imgname = self.data["imgname"]
        self.center = self.data["center"]
        self.scale = self.data["scale"]
        self.has_pose_shape = "pose" in self.data and "shape" in self.data
        self.has_pose_3d = "S" in self.data

    def __len__(self):
        return len(self.imgname)

    def _image_path(self, index):
        rel_img = self.imgname[index]
        if isinstance(rel_img, bytes):
            rel_img = rel_img.decode("utf-8")
        return join(self.image_dir, str(rel_img))

    def __getitem__(self, index):
        image_path = self._image_path(index)
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(image_path)

        img_rgb = img_bgr[:, :, ::-1].astype(np.float32)
        center = self.center[index].astype(np.float32)
        scale = float(self.scale[index])
        img_crop = crop(img_rgb, center, scale, [self.img_res, self.img_res], rot=0)
        if img_crop is None:
            raise RuntimeError("Image crop failed for {}".format(image_path))

        img_tensor = torch.from_numpy(img_crop.astype(np.float32) / 255.0).permute(2, 0, 1).float()
        item = {
            "img": self.normalize_img(img_tensor),
            "image_path": image_path,
            "sample_index": index,
            "has_smpl": torch.tensor(0, dtype=torch.bool),
            "has_pose_3d": torch.tensor(0, dtype=torch.bool),
            "pose": torch.zeros(72, dtype=torch.float32),
            "beta": torch.zeros(10, dtype=torch.float32),
            "pose_3d": torch.zeros(24, 4, dtype=torch.float32),
        }

        if self.has_pose_shape:
            item["pose"] = torch.from_numpy(self.data["pose"][index].astype(np.float32))
            item["beta"] = torch.from_numpy(self.data["shape"][index].astype(np.float32))
            item["has_smpl"] = torch.tensor(1, dtype=torch.bool)
        if self.has_pose_3d:
            item["pose_3d"] = torch.from_numpy(self.data["S"][index].astype(np.float32))
            item["has_pose_3d"] = torch.tensor(1, dtype=torch.bool)
        return item


def build_model_from_file(model_file, model_type):
    model_file = abspath(model_file)
    if not os.path.exists(model_file):
        raise FileNotFoundError(model_file)

    spec = importlib.util.spec_from_file_location("sketch_body_net_org_module", model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "sketch_body_net"):
        raise AttributeError("{} does not define sketch_body_net".format(model_file))
    return module.sketch_body_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=model_type)


def build_model(model_name, model_type, device, model_file=None):
    if model_name == "sketch_body_net":
        model = sketch_body_net(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=model_type)
    elif model_name == "sketch_body_net_2scale":
        model = sketch_body_net_2scale(smpl_mean_params=config.SMPL_MEAN_PARAMS, type=model_type)
    elif model_name == "sketch_body_net_org":
        model = build_model_from_file(model_file, model_type)
    else:
        raise ValueError("Unsupported model_name: {}".format(model_name))
    return model.to(device)


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    model_state = model.state_dict()
    matched_state = {
        k: v for k, v in state.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    missing_in_checkpoint = [k for k in model_state if k not in matched_state]
    skipped_in_checkpoint = [k for k in state if k not in matched_state]
    model_state.update(matched_state)
    model.load_state_dict(model_state)
    print("Checkpoint loaded: {} tensors matched, {} checkpoint tensors skipped, {} model tensors missing".format(
        len(matched_state), len(skipped_in_checkpoint), len(missing_in_checkpoint)))
    if missing_in_checkpoint:
        print("First missing model tensors: {}".format(", ".join(missing_in_checkpoint[:8])))
    if skipped_in_checkpoint:
        print("First skipped checkpoint tensors: {}".format(", ".join(skipped_in_checkpoint[:8])))
    return checkpoint if isinstance(checkpoint, dict) else {}


def make_gt_joints(batch, gt_vertices, j_regressor, gt_source, device):
    batch_size = batch["img"].shape[0]
    gt_joints = torch.zeros(batch_size, 17, 3, device=device)
    valid = torch.zeros(batch_size, dtype=torch.bool, device=device)

    has_smpl = batch["has_smpl"].to(device).bool()
    has_pose_3d = batch["has_pose_3d"].to(device).bool()

    use_pose_3d = has_pose_3d if gt_source == "auto" else torch.zeros_like(has_pose_3d)
    use_smpl = torch.logical_and(has_smpl, ~use_pose_3d) if gt_source == "auto" else torch.zeros_like(has_smpl)
    if gt_source == "pose3d":
        use_pose_3d = has_pose_3d
    elif gt_source == "smpl":
        use_smpl = has_smpl

    if use_pose_3d.any():
        pose_3d = batch["pose_3d"].to(device)
        gt_joints[use_pose_3d] = pose_3d[use_pose_3d][:, constants.J24_TO_J17, :3]
        valid = torch.logical_or(valid, use_pose_3d)

    if use_smpl.any():
        regressor_batch = j_regressor[None, :, :].expand(batch_size, -1, -1)
        smpl_joints = torch.matmul(regressor_batch, gt_vertices)
        pelvis = smpl_joints[:, [0], :].clone()
        smpl_joints = smpl_joints[:, constants.H36M_TO_J17, :] - pelvis
        gt_joints[use_smpl] = smpl_joints[use_smpl]
        valid = torch.logical_or(valid, use_smpl)

    return gt_joints, valid


def resolve_gt_source(dataset_name, requested_source):
    if requested_source != "auto":
        return requested_source
    return "smpl" if dataset_name in EVAL_SMPL_GT_DATASETS else "pose3d"


def evaluate(args):
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(args.device if use_cuda else "cpu")

    dataset = SketchEvalDataset(
        dataset_name=args.dataset,
        split=args.split,
        dataset_npz=args.dataset_npz,
        image_dir=args.image_dir,
        img_res=args.img_res,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False)

    model = build_model(args.model_name, args.type, device, args.model_file)
    checkpoint_meta = load_checkpoint(model, args.checkpoint)
    model.eval()

    smpl = SMPL(config.SMPL_MODEL_DIR, batch_size=args.batch_size, create_transl=False).to(device)
    j_regressor = torch.from_numpy(np.load(config.JOINT_REGRESSOR_H36M)).float().to(device)

    mpjpe_values = []
    pa_mpjpe_values = []
    shape_values = []
    pose_sample_indices = []
    pose_image_paths = []
    shape_sample_indices = []
    shape_image_paths = []
    prediction_rows = []
    gt_source = resolve_gt_source(args.dataset, args.gt_source)

    for step, batch in enumerate(tqdm(loader, desc="Eval")):
        images = batch["img"].to(device)
        gt_pose = batch["pose"].to(device)
        gt_betas = batch["beta"].to(device)

        with torch.no_grad():
            pred_rotmat, pred_betas, pred_camera = model(images)
            pred_vertices = smpl(pred_rotmat, pred_betas).vertices
            gt_vertices = smpl(gt_pose, gt_betas).vertices

        regressor_batch = j_regressor[None, :, :].expand(images.shape[0], -1, -1)
        pred_joints = torch.matmul(regressor_batch, pred_vertices)
        pred_pelvis = pred_joints[:, [0], :].clone()
        pred_joints = pred_joints[:, constants.H36M_TO_J17, :] - pred_pelvis

        gt_joints, valid_pose = make_gt_joints(batch, gt_vertices, j_regressor, gt_source, device)
        if valid_pose.any():
            pred_valid = pred_joints[valid_pose]
            gt_valid = gt_joints[valid_pose]
            mpjpe = torch.sqrt(((pred_valid - gt_valid) ** 2).sum(dim=-1)).mean(dim=-1)
            mpjpe_values.extend(mpjpe.detach().cpu().numpy().tolist())

            pa_mpjpe = reconstruction_error(pred_valid.detach().cpu().numpy(), gt_valid.detach().cpu().numpy())
            pa_mpjpe_values.extend(pa_mpjpe.tolist())

            valid_pose_cpu = valid_pose.detach().cpu().numpy().astype(bool)
            sample_indices = batch["sample_index"].detach().cpu().numpy().astype(np.int64)
            image_paths = list(batch["image_path"])
            pose_sample_indices.extend(sample_indices[valid_pose_cpu].tolist())
            pose_image_paths.extend([image_paths[i] for i, keep in enumerate(valid_pose_cpu) if keep])

        valid_shape = batch["has_smpl"].to(device).bool()
        if args.eval_shape and valid_shape.any():
            shape_err = torch.sqrt(((pred_vertices[valid_shape] - gt_vertices[valid_shape]) ** 2).sum(dim=-1)).mean(dim=-1)
            shape_values.extend(shape_err.detach().cpu().numpy().tolist())

            valid_shape_cpu = valid_shape.detach().cpu().numpy().astype(bool)
            sample_indices = batch["sample_index"].detach().cpu().numpy().astype(np.int64)
            image_paths = list(batch["image_path"])
            shape_sample_indices.extend(sample_indices[valid_shape_cpu].tolist())
            shape_image_paths.extend([image_paths[i] for i, keep in enumerate(valid_shape_cpu) if keep])

        if args.save_predictions:
            for row_idx, image_path in enumerate(batch["image_path"]):
                prediction_rows.append({
                    "image_path": image_path,
                    "sample_index": int(batch["sample_index"][row_idx]),
                    "camera": pred_camera[row_idx].detach().cpu().numpy(),
                    "betas": pred_betas[row_idx].detach().cpu().numpy(),
                })

        if args.max_batches is not None and step + 1 >= args.max_batches:
            break

    results = {
        "dataset": args.dataset,
        "checkpoint": args.checkpoint,
        "seed": checkpoint_meta.get("seed", None),
        "num_samples": len(dataset),
        "num_pose_samples": len(mpjpe_values),
        "gt_source": gt_source,
    }
    if mpjpe_values:
        results["MPJPE CNN"] = float(np.mean(mpjpe_values) * 1000.0)
        results["Reconstruction Error CNN"] = float(np.mean(pa_mpjpe_values) * 1000.0)
    if shape_values:
        results["Shape Error (CNN)"] = float(np.mean(shape_values) * 1000.0)

    print("\n*** Final Results ***")
    if "MPJPE CNN" in results:
        print("MPJPE CNN: {}".format(results["MPJPE CNN"]))
        print("Reconstruction Error CNN: {}".format(results["Reconstruction Error CNN"]))
    else:
        print("No valid pose samples were found for gt_source={}".format(gt_source))
    if "Shape Error (CNN)" in results:
        print("Shape Error (CNN): {}".format(results["Shape Error (CNN)"]))
    print()

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=4)
        print("Saved metrics JSON: {}".format(args.output_json))

    if args.per_sample_npz:
        output_npz = args.per_sample_npz
        os.makedirs(os.path.dirname(os.path.abspath(output_npz)), exist_ok=True)
        np.savez(
            output_npz,
            dataset=np.array(args.dataset),
            checkpoint=np.array(args.checkpoint),
            seed=np.array(checkpoint_meta.get("seed", -1)),
            gt_source=np.array(gt_source),
            pose_sample_index=np.asarray(pose_sample_indices, dtype=np.int64),
            pose_image_path=np.asarray(pose_image_paths),
            mpjpe_mm=np.asarray(mpjpe_values, dtype=np.float64) * 1000.0,
            pa_mpjpe_mm=np.asarray(pa_mpjpe_values, dtype=np.float64) * 1000.0,
            shape_sample_index=np.asarray(shape_sample_indices, dtype=np.int64),
            shape_image_path=np.asarray(shape_image_paths),
            shape_error_mm=np.asarray(shape_values, dtype=np.float64) * 1000.0,
        )
        print("Saved per-sample metrics: {}".format(output_npz))

    if args.save_predictions:
        output_npz = args.save_predictions
        os.makedirs(os.path.dirname(os.path.abspath(output_npz)), exist_ok=True)
        np.savez(output_npz, predictions=np.array(prediction_rows, dtype=object))
        print("Saved predictions: {}".format(output_npz))

    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint .pt file")
    parser.add_argument("--dataset", default="sketch-mpi-inf-3dhp",
                        help="Dataset name in config.py, or a name for --dataset_npz/--image_dir")
    parser.add_argument("--dataset_npz", default=None,
                        help="Optional npz annotation path. Overrides config.DATASET_FILES")
    parser.add_argument("--image_dir", default=None,
                        help="Optional image root path. Overrides config.DATASET_FOLDERS")
    parser.add_argument("--split", default="valid", choices=["valid", "train"])
    parser.add_argument("--model_name", default="sketch_body_net",
                        choices=["sketch_body_net", "sketch_body_net_2scale", "sketch_body_net_org"])
    parser.add_argument("--model_file", default="sketch_body_net_org copy.py",
                        help="Python file for --model_name sketch_body_net_org")
    parser.add_argument("--type", default="all", choices=["3d", "2d", "all"])
    parser.add_argument("--gt_source", default="auto", choices=["auto", "pose3d", "smpl"],
                        help="Which ground truth to use for pose metrics")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_res", type=int, default=224)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval_shape", action="store_true",
                        help="Also compute per-vertex shape error when SMPL GT is available")
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--per_sample_npz", default=None,
                        help="Optional npz path for per-sample MPJPE/PA-MPJPE/shape errors")
    parser.add_argument("--save_predictions", default=None,
                        help="Optional npz path for lightweight prediction metadata")
    parser.add_argument("--max_batches", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
