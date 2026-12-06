import gc
import math
import queue
import threading
import time
import traceback

import cv2
import numpy as np
import torch
from diffusers import (
    StableDiffusionAdapterPipeline,
    AutoencoderTiny,
    StableDiffusionPipeline,
    T2IAdapter,
    TCDScheduler,
)
from ultralytics import YOLO

# Settings

SIZE = 384
POSE_SIZE = 512
YOLO_SIZE = 416

STEPS = 1
GUIDANCE = 0.0

CAMERA_INDEX = 0
SEED = 12345

CONFIDENCE = 0.25
SMOOTHING = 0.65
MOVEMENT_THRESHOLD = 2.5
ADAPTER_STRENGTH = 1.0

DEVICE = "cuda"
DTYPE = torch.float16

BASE_MODEL = "KBlueLeaf/kohaku-v2.1"
POSE_ADAPTER = "TencentARC/t2iadapter_openpose_sd14v1"
TINY_VAE = "madebyollin/taesd"

HYPER_MODEL = "ByteDance/Hyper-SD"
HYPER_WEIGHT = "Hyper-SD15-1step-lora.safetensors"

# Character details

CHARACTER = (
    "masterpiece, best quality, anime illustration, "
    "solo, 1boy, adult male, masculine face, "
    "short black hair, blue eyes, fully clothed, "
    "clean lineart, cel shading, solid white background"
)

OUTFITS = [
    "blue winter jacket, black shirt, black trousers",
    "red hoodie, black cargo trousers",
    "black suit, white shirt, black trousers",
    "green jacket, beige shirt, brown trousers"
]

# Threads share the latest available data through these queues

pose_queue = queue.Queue(maxsize=1)
output_queue = queue.Queue(maxsize=1)
stop_event = threading.Event()

status = "Loading models..."
generation_time = 0.0
generated_count = 0


def put_latest(q, item):
    """Keep only the newest item in a queue."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass

        try:
            q.put_nowait(item)
        except queue.Full:
            pass


# OpenPose layout
# YOLO provides 17 COCO points. OpenPose needs 18, with the neck
# placed halfway between the shoulders.

COCO_MAP = [
    0, -1, 6, 8, 10, 5, 7, 9,
    12, 14, 16, 11, 13, 15, 2, 1, 4, 3
]

PAIRS = [
    (1, 2), (1, 5), (2, 3), (3, 4),
    (5, 6), (6, 7), (1, 8), (8, 9),
    (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16),
    (0, 15), (15, 17)
]

COLORS_RGB = [
    (255, 0, 0), (255, 85, 0),
    (255, 170, 0), (255, 255, 0),
    (170, 255, 0), (85, 255, 0),
    (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255),
    (170, 0, 255), (255, 0, 255),
    (255, 0, 170), (255, 0, 85)
]

COLORS = [c[::-1] for c in COLORS_RGB]


# Image preparation

def letterbox(frame):
    """Resize the image and centre it on a square canvas."""
    h, w = frame.shape[:2]
    scale = min(POSE_SIZE / w, POSE_SIZE / h)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    resized = cv2.resize(frame, (nw, nh))
    canvas = np.zeros((POSE_SIZE, POSE_SIZE, 3), np.uint8)

    x = (POSE_SIZE - nw) // 2
    y = (POSE_SIZE - nh) // 2

    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def valid_points(points):
    """Check that a keypoint is reliable and appears on the canvas."""
    return (
        np.isfinite(points).all(axis=1)
        & (points[:, 2] >= CONFIDENCE)
        & (points[:, 0] > 0)
        & (points[:, 1] > 0)
        & (points[:, 0] < POSE_SIZE)
        & (points[:, 1] < POSE_SIZE)
    )


def convert_pose(raw):
    """Convert YOLO keypoints to the OpenPose format."""
    points = np.zeros((18, 3), np.float32)

    for i, source in enumerate(COCO_MAP):
        if source >= 0:
            points[i] = raw[source]

    if valid_points(raw)[[5, 6]].all():
        points[1, :2] = (raw[5, :2] + raw[6, :2]) / 2
        points[1, 2] = min(raw[5, 2], raw[6, 2])

    return points


def smooth_pose(current, previous):
    """Blend with the previous pose to smooth out jitter."""
    if previous is None:
        return current.copy()

    shared = valid_points(current) & valid_points(previous)
    result = current.copy()

    result[shared, :2] = (
        SMOOTHING * current[shared, :2]
        + (1 - SMOOTHING) * previous[shared, :2]
    )

    return result


# Pose detection

def detect_body(model, frame):
    result = model.predict(
        frame,
        device="cpu",
        imgsz=YOLO_SIZE,
        conf=0.35,
        max_det=1,
        verbose=False
    )[0]

    kp = result.keypoints

    if kp is None or len(kp.data) == 0:
        return None

    raw = kp.data[0].cpu().numpy()

    if raw.shape != (17, 3):
        return None

    points = convert_pose(raw)

    if valid_points(points).sum() < 5:
        return None

    return points


# Drawing the skeleton

def draw_pose(points, size=POSE_SIZE):
    canvas = np.zeros((size, size, 3), np.uint8)

    if points is None:
        return canvas

    valid = valid_points(points)
    xy = points[:, :2] * size / POSE_SIZE

    # Draw the joints first.
    for i, point in enumerate(xy):
        if valid[i]:
            cv2.circle(
                canvas,
                tuple(np.rint(point).astype(int)),
                4, COLORS[i], -1
            )

    # Then connect them with coloured limbs.
    for i, (a, b) in enumerate(PAIRS):

        if not valid[[a, b]].all():
            continue

        p1, p2 = xy[a], xy[b]
        dx, dy = p2 - p1
        length = math.hypot(dx, dy)

        if length < 1:
            continue

        centre = tuple(np.rint((p1 + p2) / 2).astype(int))
        angle = int(math.degrees(math.atan2(dy, dx)))

        polygon = cv2.ellipse2Poly(
            centre,
            (max(1, int(length / 2)), 4),
            angle, 0, 360, 1
        )

        # Blend just the area occupied by the limb.
        x, y, w, h = cv2.boundingRect(polygon)

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(size, x + w), min(size, y + h)

        if x2 <= x1 or y2 <= y1:
            continue

        region = canvas[y1:y2, x1:x2]
        overlay = region.copy()

        local = polygon - np.array([x1, y1], np.int32)

        cv2.fillConvexPoly(overlay, local, COLORS[i])

        cv2.addWeighted(
            region, 0.4,
            overlay, 0.6,
            0, dst=region
        )

    return canvas

# Check whether the pose has moved enough to need a new image

def pose_changed(current, previous):
    """Return True when it is worth generating again."""
    if previous is None:
        return True

    valid = valid_points(current)
    old_valid = valid_points(previous)

    if not np.array_equal(valid, old_valid):
        return True

    if not valid.any():
        return False

    movement = np.linalg.norm(
        current[valid, :2] - previous[valid, :2],
        axis=1
    )

    return (
        movement.mean() >= MOVEMENT_THRESHOLD
        or movement.max() >= 8
    )


# Prompt and outfit handling

def make_prompt(points, outfit):
    valid = valid_points(points)

    if valid[10] and valid[13]:
        framing = "full body, entire character visible"
    elif valid[8] or valid[11]:
        framing = "upper body, waist up"
    else:
        framing = "upper body portrait"

    return f"{CHARACTER}, {OUTFITS[outfit]}, {framing}"


# Set up the image generation pipeline

def load_pipeline():
    global status

    status = "Loading T2I-Adapter..."
    print(status)

    adapter = T2IAdapter.from_pretrained(
        POSE_ADAPTER,
        torch_dtype=DTYPE
    )

    status = "Loading anime model..."
    print(status)

    pipe = StableDiffusionAdapterPipeline.from_pretrained(
        BASE_MODEL,
        adapter=adapter,
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False
    )

    # We use a temporary standard pipeline to load and merge the LoRA.
    # The model weights are shared, so this does not duplicate them.
    lora_pipe = StableDiffusionPipeline.from_pipe(
        pipe,
        torch_dtype=DTYPE
    )

    status = "Loading single-step Hyper-SD..."
    print(status)

    lora_pipe.load_lora_weights(
        HYPER_MODEL,
        weight_name=HYPER_WEIGHT
    )

    pipe.scheduler = TCDScheduler.from_config(
        pipe.scheduler.config
    )

    # Fold the LoRA weights into the main model.
    lora_pipe.fuse_lora()
    lora_pipe.unload_lora_weights()

    pipe.unet = lora_pipe.unet
    pipe.text_encoder = lora_pipe.text_encoder

    del lora_pipe

    status = "Loading TAESD decoder..."
    print(status)

    pipe.vae = AutoencoderTiny.from_pretrained(
        TINY_VAE,
        torch_dtype=DTYPE
    )

    # Use channels-last memory layout for the convolutional layers.
    for model in (pipe.unet, pipe.vae, pipe.adapter):
        model.eval()
        model.to(memory_format=torch.channels_last)

    gc.collect()

    free_vram = torch.cuda.mem_get_info()[0] / 1024**3
    offloaded = free_vram < 4.8

    # Keep the models on the GPU if there is enough room.
    if not offloaded:
        try:
            pipe.to(DEVICE)
        except torch.cuda.OutOfMemoryError:
            offloaded = True

    if offloaded:
        pipe.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        pipe.enable_model_cpu_offload()

        print("Memory mode: CPU offload")
    else:
        print("Memory mode: GPU resident")

    pipe.set_progress_bar_config(disable=True)

    status = "Ready"
    print("All models loaded successfully.")

    return pipe, offloaded


# Image generation

@torch.inference_mode()
def generate(pipe, points, outfit, size, cache, offloaded):

    prompt = make_prompt(points, outfit)

    # Save text embeddings so repeated outfits do not have to run CLIP again.
    if prompt not in cache:

        positive, _ = pipe.encode_prompt(
            prompt=prompt,
            device=torch.device(DEVICE),
            num_images_per_prompt=1,
            do_classifier_free_guidance=False
        )

        target = "cpu" if offloaded else DEVICE
        cache[prompt] = positive.detach().to(target)

    positive = cache[prompt]

    # Convert the skeleton straight into a GPU tensor.
    skeleton = draw_pose(points, size)
    rgb = cv2.cvtColor(skeleton, cv2.COLOR_BGR2RGB)

    control = (
        torch.from_numpy(rgb)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=DEVICE, dtype=DTYPE)
        .div_(255.0)
        .contiguous(memory_format=torch.channels_last)
    )

    # Reusing the seed for the initial noise helps keep the character consistent.
    generator = torch.Generator(
        device=DEVICE
    ).manual_seed(SEED)

    result = pipe(
        prompt_embeds=positive,
        image=control,
        height=size,
        width=size,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        adapter_conditioning_scale=ADAPTER_STRENGTH,
        generator=generator,
        eta=1.0,
        output_type="np" if offloaded else "latent"
    )

    if offloaded:
        # Use normal image decoding when CPU offloading is active.
        image = (
            np.clip(result.images[0], 0, 1) * 255
        ).astype(np.uint8)

    else:
        # Decode the latent result directly on the GPU.
        latents = result.images / pipe.vae.config.scaling_factor

        decoded = pipe.vae.decode(
            latents,
            return_dict=False
        )[0]

        # Move the result back to 8-bit form before transferring it to the CPU.
        image = (
            (decoded[0] / 2 + 0.5)
            .clamp(0, 1)
            .mul(255)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )

    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
