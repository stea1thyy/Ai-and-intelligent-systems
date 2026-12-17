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
YOLO_SIZE = 512

STEPS = 1
GUIDANCE = 0.0

CAMERA_INDEX = 0
SEED = 12345

CONFIDENCE = 0.25
SMOOTHING = 0.65
MOVEMENT_THRESHOLD = 2.5
HOLD_TIME = 0.25
ARM_CONFIDENCE = 0.1
ARM_HOLD_TIME = 0.8
FACE_CONFIDENCE = 0.4
ADAPTER_STRENGTH = 1.0

DEVICE = "cuda"
DTYPE = torch.float16

YOLO_DEVICE = 0  # 0 = gpu, "cpu" = processor
MIN_FREE_VRAM = 4.3

YOLO_MODEL = "yolov8s-pose.pt"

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
    "detailed hands, five fingers, "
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
yolo_stream = None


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

# elbows and wrists get covered by the body a lot, so they get a
# lower confidence bar and are held for longer when they drop out
ARM_JOINTS = [3, 4, 6, 7]
ARM_PARENT = {3: 2, 4: 3, 6: 5, 7: 6}

JOINT_CONF = np.full(18, CONFIDENCE, np.float32)
JOINT_CONF[ARM_JOINTS] = ARM_CONFIDENCE

JOINT_HOLD = np.full(18, HOLD_TIME, np.float32)
JOINT_HOLD[ARM_JOINTS] = ARM_HOLD_TIME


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


def valid_points(points, threshold=JOINT_CONF):
    """Check that a keypoint is reliable and appears on the canvas."""
    return (
        np.isfinite(points).all(axis=1)
        & (points[:, 2] >= threshold)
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

    if valid_points(raw, CONFIDENCE)[[5, 6]].all():
        points[1, :2] = (raw[5, :2] + raw[6, :2]) / 2
        points[1, 2] = min(raw[5, 2], raw[6, 2])

    return points


def reject_noise(points, previous):
    """Drop weak elbow/wrist guesses that jump around or sit on the face."""
    ok = valid_points(points)

    if previous is None:
        was_ok = np.zeros(18, bool)
    else:
        was_ok = valid_points(previous)

    scale = 100.0

    if ok[[2, 5]].all():
        scale = max(np.linalg.norm(points[2, :2] - points[5, :2]), 40.0)

    for j in ARM_JOINTS:
        if not ok[j]:
            continue

        conf = points[j, 2]

        # a weak guess only counts if the joint was already there
        if conf < CONFIDENCE:
            if not was_ok[j] or np.linalg.norm(
                points[j, :2] - previous[j, :2]
            ) > scale:
                points[j, 2] = 0
                continue

        # a wrist on top of the face is usually wrong unless it's sure
        if j in (4, 7) and ok[0] and conf < FACE_CONFIDENCE:
            if np.linalg.norm(points[j, :2] - points[0, :2]) < 0.8 * scale:
                points[j, 2] = 0

    return points


def smooth_pose(current, previous, age, dt):
    """Blend with the previous pose to smooth out jitter.
    A joint that drops out for a moment stays where it was."""
    if previous is None:
        age[:] = 0
        return current.copy()

    now_ok = valid_points(current)
    was_ok = valid_points(previous)

    shared = now_ok & was_ok
    result = current.copy()

    result[shared, :2] = (
        SMOOTHING * current[shared, :2]
        + (1 - SMOOTHING) * previous[shared, :2]
    )

    # lost this frame, hold the old spot until the hold runs out
    age[now_ok] = 0

    lost = was_ok & ~now_ok
    age[lost] += dt

    keep = lost & (age <= JOINT_HOLD)
    result[keep] = previous[keep]

    # a held elbow or wrist moves with its parent so the arm doesn't freeze
    ok = valid_points(result)

    for j in ARM_JOINTS:
        p = ARM_PARENT[j]

        if keep[j] and was_ok[p] and ok[p]:
            result[j, :2] = (
                previous[j, :2] + result[p, :2] - previous[p, :2]
            )

    return result


# Pose detection

def detect_body(model, frame):
    # own stream so this doesn't wait behind the diffusion kernels
    with torch.cuda.stream(yolo_stream):
        result = model.predict(
            frame,
            device=YOLO_DEVICE,
            half=YOLO_DEVICE != "cpu",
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

    if valid.sum() < 5:
        return canvas

    # Get the bounding box of detected joints.
    xy = points[:, :2].copy()
    detected = xy[valid]

    min_xy = detected.min(axis=0)
    max_xy = detected.max(axis=0)

    # Calculate a scale that fits the pose inside 80% of the canvas.
    extent = np.maximum(max_xy - min_xy, 1)

    scale = min(
        (size * 0.8) / extent[0],
        (size * 0.8) / extent[1]
    )

    # Centre the detected pose.
    centre = (min_xy + max_xy) / 2

    xy = (xy - centre) * scale + size / 2

    # Draw limbs first.
    for i, (a, b) in enumerate(PAIRS):
        if not valid[[a, b]].all():
            continue

        p1, p2 = xy[a], xy[b]

        p1 = tuple(np.rint(p1).astype(int))
        p2 = tuple(np.rint(p2).astype(int))

        cv2.line(
            canvas,
            p1,
            p2,
            COLORS[i],
            6,
            cv2.LINE_AA
        )

    # Draw joints on top.
    for i, point in enumerate(xy):
        if valid[i]:
            cv2.circle(
                canvas,
                tuple(np.rint(point).astype(int)),
                5,
                COLORS[i],
                -1,
                cv2.LINE_AA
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
    offloaded = free_vram < MIN_FREE_VRAM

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

# Generation runs separately so pose tracking stays responsive

def diffusion_worker():
    global status, generation_time, generated_count

    size = SIZE
    cache = {}

    previous = None
    previous_session = None
    last_log = 0.0

    try:
        pipe, offloaded = load_pipeline()

        while not stop_event.is_set():

            try:
                points, outfit, timestamp, session = (
                    pose_queue.get(timeout=0.2)
                )
            except queue.Empty:
                continue

            # A nearly identical pose does not need another image.
            if (
                session == previous_session
                and not pose_changed(points, previous)
            ):
                continue

            while not stop_event.is_set():

                start = time.perf_counter()
                status = "Generating..."
                failed = False

                try:
                    image = generate(
                        pipe, points, outfit,
                        size, cache, offloaded
                    )

                except torch.cuda.OutOfMemoryError:
                    failed = True

                # Try to recover from a VRAM shortage.
                if failed:
                    print("VRAM limit reached. Recovering...")

                    cache.clear()

                    if offloaded:
                        pipe.maybe_free_model_hooks()

                    gc.collect()
                    torch.cuda.empty_cache()

                    if size > 320:
                        size = 320

                    elif size > 256:
                        size = 256

                    elif not offloaded:
                        pipe.to("cpu")

                        gc.collect()
                        torch.cuda.empty_cache()

                        pipe.enable_model_cpu_offload()
                        offloaded = True

                    else:
                        raise RuntimeError("Insufficient VRAM.")

                    print("Resolution:", size)

                    # Reuse the newest pose for the retry.
                    try:
                        points, outfit, timestamp, session = (
                            pose_queue.get_nowait()
                        )
                    except queue.Empty:
                        pass

                    continue

                generation_time = time.perf_counter() - start
                generated_count += 1

                previous = points.copy()
                previous_session = session

                put_latest(output_queue, (image, session))

                now = time.perf_counter()

                # Avoid flooding the terminal with generation logs.
                if now - last_log >= 1:

                    print(
                        f"Generation: {generation_time * 1000:.0f}ms | "
                        f"Inference: {1 / generation_time:.1f} FPS | "
                        f"Latency: {(now - timestamp) * 1000:.0f}ms | "
                        f"{size}x{size}"
                    )

                    last_log = now

                status = "Ready"
                break

    except Exception as error:
        status = f"AI error: {type(error).__name__}"
        traceback.print_exc()


# Main app loop

def main():
    global yolo_stream

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch required.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    print("=" * 45)
    print("POSE PAINTER")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Resolution:", SIZE)
    print("Diffusion steps:", STEPS)
    print("Mode: Single-step Hyper-SD")
    print("=" * 45)

    if YOLO_DEVICE != "cpu":
        yolo_stream = torch.cuda.Stream()

    # Start YOLO before loading the heavier diffusion model.
    yolo = YOLO(YOLO_MODEL)

    dummy = np.zeros(
        (POSE_SIZE, POSE_SIZE, 3),
        np.uint8
    )

    detect_body(yolo, dummy)

    # Open the webcam
    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open webcam.")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    window = "Pose Painter"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, POSE_SIZE * 2, POSE_SIZE)

    skeleton = np.zeros(
        (POSE_SIZE, POSE_SIZE, 3),
        np.uint8
    )

    latest_ai = np.full_like(skeleton, 255)

    # Let image generation run independently from pose tracking.
    worker = threading.Thread(
        target=diffusion_worker,
        daemon=True
    )

    worker.start()

    previous = None
    age = np.zeros(18, np.float32)
    outfit = 0
    session = 0

    gesture_start = None
    gesture_triggered = False
    last_seen = 0.0

    pose_frames = 0
    ai_frames = 0
    pose_fps = 0.0
    ai_fps = 0.0
    fps_start = time.perf_counter()

    print("Raise both hands to change the outfit.")
    print("N = next outfit | Q = quit")

    try:
        while not stop_event.is_set():

            ret, frame = cap.read()

            if not ret:
                break

            timestamp = time.perf_counter()

            frame = letterbox(cv2.flip(frame, 1))
            points = detect_body(yolo, frame)

            now = time.perf_counter()

            if points is not None:

                points = reject_noise(points, previous)
                points = smooth_pose(points, previous, age, now - last_seen)

                previous = points.copy()
                last_seen = now

                skeleton = draw_pose(points)

                # Check whether both hands are raised.
                valid = valid_points(points)

                raised = (
                    valid[[2, 4, 5, 7]].all()
                    and points[4, 1] < points[2, 1] - 15
                    and points[7, 1] < points[5, 1] - 15
                )

                # Keep it held for 0.8 seconds before switching.
                if raised:

                    if gesture_start is None:
                        gesture_start = now

                    if (
                        now - gesture_start >= 0.8
                        and not gesture_triggered
                    ):
                        outfit = (outfit + 1) % len(OUTFITS)
                        session += 1
                        gesture_triggered = True

                        print("Outfit:", OUTFITS[outfit])

                else:
                    gesture_start = None
                    gesture_triggered = False

                # Give the worker the newest pose.
                put_latest(
                    pose_queue,
                    (points.copy(), outfit, timestamp, session)
                )

            else:
                gesture_start = None

                # Reset tracking after the person has been gone briefly.
                if now - last_seen > 0.5:

                    if previous is not None:
                        session += 1

                        try:
                            pose_queue.get_nowait()
                        except queue.Empty:
                            pass

                    previous = None
                    gesture_triggered = False
                    skeleton.fill(0)

            # Pick up the newest generated image.
            try:
                image, image_session = output_queue.get_nowait()

                if image_session == session and previous is not None:

                    latest_ai = cv2.resize(
                        image,
                        (POSE_SIZE, POSE_SIZE),
                        interpolation=cv2.INTER_CUBIC
                    )

                    ai_frames += 1

            except queue.Empty:
                pass

            # Keep track of pose and display FPS.
            pose_frames += 1
            elapsed = time.perf_counter() - fps_start

            if elapsed >= 2:

                pose_fps = pose_frames / elapsed
                ai_fps = ai_frames / elapsed

                print(
                    f"Tracking: {pose_fps:.1f} FPS | "
                    f"Displayed AI: {ai_fps:.1f} FPS"
                )

                pose_frames = 0
                ai_frames = 0

                fps_start = time.perf_counter()

            # Show the pose and generated character side by side.
            combined = np.hstack((skeleton, latest_ai))

            cv2.putText(
                combined,
                f"POSE: {pose_fps:.1f} FPS",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1
            )

            label = (
                f"AI: {ai_fps:.1f} FPS | "
                f"{generation_time * 1000:.0f}ms"
                if generated_count else status
            )

            if "error" in status.lower():
                label = status

            cv2.putText(
                combined,
                label,
                (POSE_SIZE + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1
            )

            cv2.imshow(window, combined)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            # Let the player switch outfits manually.
            if key == ord("n"):
                outfit = (outfit + 1) % len(OUTFITS)
                session += 1

                print("Outfit:", OUTFITS[outfit])

            try:
                if cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

    except KeyboardInterrupt:
        pass

    finally:
        stop_event.set()

        cap.release()
        cv2.destroyAllWindows()

        # don't hang here if the models are still loading
        worker.join(timeout=5)

        print("Program stopped.")
        print("Generated images:", generated_count)


if __name__ == "__main__":
    main()