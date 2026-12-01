import cv2
import numpy as np
import torch
import threading
import queue
import traceback
import time
import os

from PIL import Image
from ultralytics import YOLO
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    LCMScheduler
)

SIZE = 512
CAMERA_INDEX = 0
# Keeping the seed fixed makes prompt and setting changes easier to compare.
SEED = 12345

# 384 uses less VRAM 512 gives a larger result.
GENERATION_SIZE = 512

# Keep model weights in RAM and move them to the GPU as needed.
USE_CPU_OFFLOAD = True

# Optional reference image for a consistent character.
USE_REFERENCE_IMAGE = False
REFERENCE_IMAGE_PATH = "character.png"

PROMPT = (
    "anime illustration, solo, one young adult man, "
    "full body, short hair, blue hoodie, blue jeans, "
    "consistent character design, clean anime line art, "
    "simple white background, detailed face"
)

NEGATIVE_PROMPT = (
    "female, girl, woman, multiple people, duplicate limbs, extra fingers, "
    "deformed anatomy, blurry, low quality, "
    "complex background, cropped body"
)

# CUDA is required for model loading.
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA unavailable. Install CUDA-enabled PyTorch."
    )

DEVICE = "cuda"
DTYPE = torch.float16

properties = torch.cuda.get_device_properties(0)
vram_gb = properties.total_memory / (1024 ** 3)

print("=" * 50)
print("GPU:", torch.cuda.get_device_name(0))
print(f"VRAM: {vram_gb:.2f} GB")
print("=" * 50)

print("Loading ControlNet...")

controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/control_v11p_sd15_openpose",
    torch_dtype=DTYPE
)

print("Loading Stable Diffusion...")

pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=DTYPE,
    safety_checker=None
)

# LCM handles the four step generation.
pipe.scheduler = LCMScheduler.from_config(
    pipe.scheduler.config
)

pipe.load_lora_weights(
    "latent-consistency/lcm-lora-sdv1-5"
)

pipe.fuse_lora()

reference_image = None

if USE_REFERENCE_IMAGE:

    if not os.path.isfile(REFERENCE_IMAGE_PATH):
        raise FileNotFoundError(
            f"Reference image missing: {REFERENCE_IMAGE_PATH}"
        )

    reference_image = Image.open(
        REFERENCE_IMAGE_PATH
    ).convert("RGB")

    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="models",
        weight_name="ip-adapter_sd15.bin"
    )

    pipe.set_ip_adapter_scale(0.5)

# Turn on memory saving options supported by diffusers.
if hasattr(pipe, "enable_vae_slicing"):
    pipe.enable_vae_slicing()
elif hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()

if hasattr(pipe, "enable_attention_slicing"):
    pipe.enable_attention_slicing()

# Move model weights between CPU and GPU to keep VRAM free.
if USE_CPU_OFFLOAD:
    pipe.enable_model_cpu_offload()
else:
    pipe.to(DEVICE)

print("Loading YOLO...")

yolo = YOLO("yolov8n-pose.pt")

print("Models loaded.")

# Keep only the latest frame in each queue.
# Generation is slower than pose detection, so processing old frames would add lag.
pose_queue = queue.Queue(maxsize=1)
output_queue = queue.Queue(maxsize=1)

stop_event = threading.Event()

def put_latest(q, item):
    # Replace an older queued item with the latest one.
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


# Adds padding instead of stretching or squashing the frame.
# Stretching the webcam image would distort the pose ControlNet sees.
def letterbox(image, size=512):

    h, w = image.shape[:2]

    scale = min(size / w, size / h)

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h)
    )

    canvas = np.zeros(
        (size, size, 3),
        dtype=np.uint8
    )

    x = (size - new_w) // 2
    y = (size - new_h) // 2

    canvas[
        y:y + new_h,
        x:x + new_w
    ] = resized

    return canvas

# OpenPose uses 18 keypoints, while YOLO gives 17.
# The neck point below is calculated from the shoulders.

# OpenPose BODY_18 indexes:
# 0 nose, 1 neck, 2 right shoulder,
# 3 right elbow, 4 right wrist,
# 5 left shoulder, 6 left elbow,
# 7 left wrist, 8 right hip,
# 9 right knee, 10 right ankle,
# 11 left hip, 12 left knee,
# 13 left ankle, 14 right eye,
# 15 left eye, 16 right ear,
# 17 left ear.

COCO_TO_OPENPOSE = {
    0: 0,
    2: 6,
    3: 8,
    4: 10,
    5: 5,
    6: 7,
    7: 9,
    8: 12,
    9: 14,
    10: 16,
    11: 11,
    12: 13,
    13: 15,
    14: 2,
    15: 1,
    16: 4,
    17: 3
}

OPENPOSE_PAIRS = [
    (1, 2),
    (1, 5),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (1, 11),
    (11, 12),
    (12, 13),
    (1, 0),
    (0, 14),
    (14, 16),
    (0, 15),
    (15, 17)
]

# OpenPose pose colors used by the ControlNet model.
OPENPOSE_COLORS = [
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85)
]

def convert_to_openpose(xy, confidence):

    points = np.zeros(
        (18, 2),
        dtype=np.float32
    )

    scores = np.zeros(
        18,
        dtype=np.float32
    )

    for openpose_idx, coco_idx in COCO_TO_OPENPOSE.items():

        points[openpose_idx] = xy[coco_idx]
        scores[openpose_idx] = confidence[coco_idx]

    # YOLO has no neck keypoint, so we use the shoulder midpoint.
    left_shoulder = xy[5]
    right_shoulder = xy[6]

    if confidence[5] >= 0.35 and confidence[6] >= 0.35:

        points[1] = (
            left_shoulder + right_shoulder
        ) / 2

        scores[1] = min(
            confidence[5],
            confidence[6]
        )

    return points, scores

# Draw the pose image that ControlNet uses as input.
def draw_openpose(xy, confidence):

    points, scores = convert_to_openpose(
        xy,
        confidence
    )

    canvas = np.zeros(
        (SIZE, SIZE, 3),
        dtype=np.uint8
    )

    valid = (
        # Skip weak detections to avoid drawing limbs from unreliable points.
        (scores >= 0.35)
        & np.isfinite(points).all(axis=1)
    )

    for idx, (a, b) in enumerate(OPENPOSE_PAIRS):

        if not valid[a] or not valid[b]:
            continue

        p1 = tuple(
            np.rint(points[a]).astype(int)
        )

        p2 = tuple(
            np.rint(points[b]).astype(int)
        )

        # OpenCV uses BGR, but the palette is in RGB.
        rgb = OPENPOSE_COLORS[idx]
        bgr = rgb[::-1]

        cv2.line(
            canvas,
            p1,
            p2,
            bgr,
            4,
            cv2.LINE_AA
        )

    for i, point in enumerate(points):

        if not valid[i]:
            continue

        p = tuple(
            np.rint(point).astype(int)
        )

        cv2.circle(
            canvas,
            p,
            3,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )

    return canvas

# Generate images on a worker thread so webcam capture can continue.
def diffusion_worker():

    generation_count = 0

    while not stop_event.is_set():

        try:
            skeleton = pose_queue.get(
                timeout=0.2
            )
        except queue.Empty:
            continue

        try:
            start = time.perf_counter()

            control_image = Image.fromarray(
                cv2.cvtColor(
                    skeleton,
                    cv2.COLOR_BGR2RGB
                )
            )

            if GENERATION_SIZE != SIZE:
                control_image = control_image.resize(
                    (GENERATION_SIZE, GENERATION_SIZE)
                )

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(SEED)

            kwargs = {
                "prompt": PROMPT,
                "negative_prompt": NEGATIVE_PROMPT,
                "image": control_image,
                "num_inference_steps": 4,
                "guidance_scale": 1.0,
                "controlnet_conditioning_scale": 1.0,
                "generator": generator
            }

            if USE_REFERENCE_IMAGE:
                kwargs["ip_adapter_image"] = reference_image

            with torch.inference_mode():
                # Gradients are unnecessary for generation and would use extra memory.
                result = pipe(**kwargs)

            ai_image = np.asarray(
                result.images[0]
            ).copy()

            put_latest(
                output_queue,
                ai_image
            )

            generation_count += 1

            elapsed = time.perf_counter() - start

            print(
                f"Generation {generation_count}: "
                f"{elapsed:.2f}s "
                f"({1 / elapsed:.2f} generated FPS)"
            )

        except Exception:
            print("Generation failed:")
            traceback.print_exc()
            # Stop the webcam loop too; there is no worker left to generate images.
            stop_event.set()
            break

# Open the webcam.
cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    stop_event.set()
    raise RuntimeError("Cannot open webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# Avoid showing frames that have been waiting in the camera buffer.
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

worker = threading.Thread(
    target=diffusion_worker,
    daemon=True
)
worker.start()

print("Webcam running. Press Q to quit.")

frames = 0
fps_start = time.perf_counter()

try:
    while not stop_event.is_set():

        ret, frame = cap.read()

        if not ret:
            print("Webcam frame unavailable.")
            break

        # Mirror the frame like a webcam preview.
        frame = cv2.flip(frame, 1)
        frame = letterbox(frame, SIZE)

        results = yolo.predict(
            frame,
            # Leave the GPU available for image generation.
            device="cpu",
            imgsz=SIZE,
            verbose=False
        )

        keypoints = results[0].keypoints

        if (
            keypoints is not None
            and keypoints.xy is not None
            and len(keypoints.xy) > 0
        ):

            xy = keypoints.xy[0].cpu().numpy()

            if keypoints.conf is not None:
                confidence = (
                    keypoints.conf[0]
                    .cpu()
                    .numpy()
                )
            else:
                confidence = np.ones(
                    len(xy),
                    dtype=np.float32
                )

            skeleton = draw_openpose(
                xy,
                confidence
            )

            put_latest(
                pose_queue,
                skeleton
            )

            cv2.imshow(
                "Live Pose",
                skeleton
            )

        else:
            cv2.imshow(
                "Live Pose",
                np.zeros(
                    (SIZE, SIZE, 3),
                    dtype=np.uint8
                )
            )

        try:
            while True:
                ai_image = output_queue.get_nowait()

                cv2.imshow(
                    "AI Vtuber",
                    cv2.cvtColor(
                        ai_image,
                        cv2.COLOR_RGB2BGR
                    )
                )

        except queue.Empty:
            pass

        # Log webcam FPS every five seconds.
        frames += 1
        now = time.perf_counter()

        if now - fps_start >= 5:
            webcam_fps = frames / (now - fps_start)
            print(f"Pose detection FPS: {webcam_fps:.2f}")

            frames = 0
            fps_start = now

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    stop_event.set()
    cap.release()
    cv2.destroyAllWindows()
    worker.join(timeout=2)

    print("Program stopped.")