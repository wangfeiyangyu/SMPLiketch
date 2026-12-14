import argparse
import os
from os.path import basename, join, splitext

import cv2
import numpy as np
import torch
from torchvision.transforms import Normalize

import config
import constants
from models import SMPL
from models.sketchBodyNet.sketch_body_net import sketch_body_net, sketch_body_net_2scale
from utils.imutils import crop, uncrop
from utils.part_utils import PartRenderer


def build_model(model_name, device):
    if model_name == "sketch_body_net":
        model = sketch_body_net(smpl_mean_params=config.SMPL_MEAN_PARAMS)
    elif model_name == "sketch_body_net_2scale":
        model = sketch_body_net_2scale(smpl_mean_params=config.SMPL_MEAN_PARAMS)
    else:
        raise ValueError("Unsupported model_name: {}".format(model_name))
    return model.to(device)


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model_state = model.state_dict()
    matched_state = {
        k: v for k, v in state.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    model_state.update(matched_state)
    model.load_state_dict(model_state)
    skipped = len(state) - len(matched_state)
    print("Checkpoint loaded: {} tensors matched, {} tensors skipped".format(
        len(matched_state), skipped))


def read_dataset_sample(dataset_name, split, index):
    split_id = 0 if split == "valid" else 1
    npz_path = config.DATASET_FILES[split_id][dataset_name]
    data = np.load(npz_path, allow_pickle=True)

    rel_img = data["imgname"][index]
    if isinstance(rel_img, bytes):
        rel_img = rel_img.decode("utf-8")
    else:
        rel_img = str(rel_img)

    image_path = join(config.DATASET_FOLDERS[dataset_name], rel_img)
    center = data["center"][index].astype(np.float32)
    scale = float(data["scale"][index])
    return image_path, center, scale


def auto_bbox_from_image(img_bgr, rescale):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(gray[0, 0])
    threshold = 10.0
    if bg > 127:
        foreground = gray < max(0.0, bg - threshold)
    else:
        foreground = gray > min(255.0, bg + threshold)

    ys, xs = np.where(foreground)
    if len(xs) == 0 or len(ys) == 0:
        h, w = gray.shape
        bbox = np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)
    else:
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        bbox = np.array([x0, y0, x1 - x0 + 1, y1 - y0 + 1], dtype=np.float32)

    center = bbox[:2] + 0.5 * bbox[2:]
    bbox_size = max(float(bbox[2]), float(bbox[3])) * rescale
    scale = bbox_size / 200.0
    return center.astype(np.float32), float(scale), bbox


def preprocess_image(img_bgr, center, scale, img_res):
    normalize_img = Normalize(mean=constants.IMG_NORM_MEAN, std=constants.IMG_NORM_STD)
    img_rgb = img_bgr[:, :, ::-1].copy()
    img_crop_rgb = crop(img_rgb, center, scale, [img_res, img_res], rot=0)
    if img_crop_rgb is None:
        raise RuntimeError("Image crop failed. Check bbox/center/scale.")

    img_float = img_crop_rgb.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_float).permute(2, 0, 1).float()
    norm_img = normalize_img(img_tensor.clone()).unsqueeze(0)
    img_crop_bgr = img_crop_rgb[:, :, ::-1].copy()
    return norm_img, img_crop_bgr


def overlay_mask(img_bgr, mask, color=(40, 160, 255), alpha=0.55):
    out = img_bgr.copy()
    mask_bool = mask > 0.5
    if mask_bool.ndim == 3:
        mask_bool = mask_bool[:, :, 0]
    color_arr = np.array(color, dtype=np.float32)
    out_float = out.astype(np.float32)
    out_float[mask_bool] = (1.0 - alpha) * out_float[mask_bool] + alpha * color_arr
    return np.clip(out_float, 0, 255).astype(np.uint8)


def write_obj(vertices, faces, out_path):
    with open(out_path, "w") as f:
        for v in vertices:
            f.write("v {:.8f} {:.8f} {:.8f}\n".format(v[0], v[1], v[2]))
        for face in faces:
            f.write("f {} {} {}\n".format(face[0] + 1, face[1] + 1, face[2] + 1))


def make_output_prefix(out_dir, image_path, prefix, model_name):
    os.makedirs(out_dir, exist_ok=True)
    stem = splitext(basename(image_path))[0]
    if prefix:
        stem = prefix
    return join(out_dir, "{}_{}".format(stem, model_name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to a trained checkpoint .pt file")
    parser.add_argument("--model_name", default="sketch_body_net",
                        choices=["sketch_body_net", "sketch_body_net_2scale"])
    parser.add_argument("--image", default=None, help="Image path. If omitted, use --dataset and --index")
    parser.add_argument("--dataset", default="sketch-mpi-inf-3dhp",
                        choices=list(config.DATASET_FOLDERS.keys()))
    parser.add_argument("--split", default="valid", choices=["valid", "train"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--bbox", nargs=4, type=float, default=None,
                        metavar=("X", "Y", "W", "H"),
                        help="Optional bbox for --image in x y w h format")
    parser.add_argument("--bbox_rescale", type=float, default=1.2)
    parser.add_argument("--img_res", type=int, default=224)
    parser.add_argument("--out_dir", default="results/visualize")
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_obj", action="store_true")
    parser.add_argument("--skip_render", action="store_true")
    args = parser.parse_args()

    if args.image is None:
        image_path, center, scale = read_dataset_sample(args.dataset, args.split, args.index)
    else:
        image_path = args.image
        center = None
        scale = None

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)

    if args.image is not None:
        if args.bbox is not None:
            bbox = np.array(args.bbox, dtype=np.float32)
            center = bbox[:2] + 0.5 * bbox[2:]
            scale = max(float(bbox[2]), float(bbox[3])) * args.bbox_rescale / 200.0
        else:
            center, scale, _ = auto_bbox_from_image(img_bgr, args.bbox_rescale)

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(args.device if use_cuda else "cpu")
    model = build_model(args.model_name, device)
    load_checkpoint(model, args.checkpoint)
    model.eval()

    smpl = SMPL(config.SMPL_MODEL_DIR, batch_size=1, create_transl=False).to(device)
    norm_img, img_crop_bgr = preprocess_image(img_bgr, center, scale, args.img_res)
    norm_img = norm_img.to(device)

    with torch.no_grad():
        pred_rotmat, pred_betas, pred_camera = model(norm_img)
        pred_output = smpl(pred_rotmat, pred_betas)
        pred_vertices = pred_output.vertices

    out_prefix = make_output_prefix(args.out_dir, image_path, args.prefix, args.model_name)
    cv2.imwrite(out_prefix + "_input_crop.jpg", img_crop_bgr)

    pred_pose_np = pred_rotmat[0].detach().cpu().numpy()
    pred_betas_np = pred_betas[0].detach().cpu().numpy()
    pred_camera_np = pred_camera[0].detach().cpu().numpy()
    pred_vertices_np = pred_vertices[0].detach().cpu().numpy()

    np.savez(out_prefix + "_prediction.npz",
             pose_rotmat=pred_pose_np,
             betas=pred_betas_np,
             camera=pred_camera_np,
             vertices=pred_vertices_np,
             center=np.asarray(center, dtype=np.float32),
             scale=np.asarray(scale, dtype=np.float32),
             image_path=np.asarray(image_path))

    if args.save_obj:
        write_obj(pred_vertices_np, smpl.faces, out_prefix + "_mesh.obj")

    if not args.skip_render:
        if device.type != "cuda":
            raise RuntimeError("PartRenderer requires CUDA. Use --device cuda or pass --skip_render.")
        renderer = PartRenderer(render_res=args.img_res)
        mask, _ = renderer(pred_vertices, pred_camera, False)
        mask_np = mask[0].detach().cpu().numpy()
        mask_u8 = (mask_np > 0.5).astype(np.uint8) * 255
        cv2.imwrite(out_prefix + "_mask.png", mask_u8)

        overlay_crop = overlay_mask(img_crop_bgr, mask_np)
        cv2.imwrite(out_prefix + "_overlay_crop.jpg", overlay_crop)

        orig_mask = uncrop(mask_u8, center, scale, img_bgr.shape[:2], is_rgb=False)
        overlay_orig = overlay_mask(img_bgr, orig_mask > 127)
        cv2.imwrite(out_prefix + "_overlay_orig.jpg", overlay_orig)

    print("Saved visualization outputs with prefix: {}".format(out_prefix))


if __name__ == "__main__":
    main()
