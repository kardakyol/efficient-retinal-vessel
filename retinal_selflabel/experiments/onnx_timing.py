# how long does one image take on a single CPU core, how much memory does it need, and is the mask still as good?
# Linux only

import argparse, json, os, time
from multiprocessing import get_context

import cv2
import numpy as np

# with one of these the CPU multiplies and adds 8-bit integers in one step, the first two are x86 and the last one is ARM
INT8_INSTRUCTIONS = ["avx512_vnni", "avx_vnni", "asimddp"]


# the photo as the model expects it: RGB, 0 to 1, colours first
def read_photo(path, img_size):
    photo = cv2.imread(path)
    if photo is None:
        raise FileNotFoundError(path)
    photo = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    photo = cv2.resize(photo, (img_size, img_size))
    photo = photo.astype(np.float32) / 255
    return photo.transpose(2, 0, 1)[None]


def load_pytorch(path):
    import torch
    from retinal_selflabel.core.models import create_model
    torch.set_num_threads(1)
    model = create_model("unet", "resnet34", None, 3, 1)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    def run(image):
        with torch.inference_mode():
            return model(torch.from_numpy(image)).numpy()
    return run


def load_onnx(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def run(image):
        return session.run(None, {"image": image})[0]
    return run


def load(path):
    if path.endswith(".pt"):
        return load_pytorch(path)
    return load_onnx(path)


# the most memory this process has used so far
def peak_memory_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024


def cpu_info():
    with open("/proc/cpuinfo") as f:
        lines = f.read().splitlines()
    name = "unknown"
    flags = []
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            name = value.strip()
        if key.strip() in ("flags", "Features"):
            flags = value.split()
    return name, [x for x in INT8_INSTRUCTIONS if x in flags]


# runs in its own process, so the memory of one model is not added to the next one
def measure(path, photo_path, img_size, runs, core):
    # from here on the process may only use this one core
    os.sched_setaffinity(0, {core})
    image = read_photo(photo_path, img_size)
    run = load(path)

    # the first runs are slower, they are not counted
    for _ in range(3):
        run(image)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        run(image)
        times.append(1000 * (time.perf_counter() - start))
    return times, peak_memory_mb(), len(os.sched_getaffinity(0))


# Dice on the test images, scored like everywhere else in this repo
# an INT8 file gives slightly different masks on different CPUs, so its score has to come from the CPU that is timed
def test_dice(path, data_dir, split_file, img_size):
    import torch
    from retinal_selflabel.core.datasets import RetinalVesselDataset, feature_discovery, transform_images
    from retinal_selflabel.core.utils import compute_all_metrics

    samples = {}
    for sample in feature_discovery(data_dir):
        samples[f"{sample['dataset']}/{sample['id']}"] = sample
    with open(split_file) as f:
        names = json.load(f)["test"]
    data = RetinalVesselDataset([samples[name] for name in names],
                                transform=transform_images("validation", img_size), return_fov=True)

    run = load(path)
    scores = []
    for i in range(len(data)):
        image, mask, fov = data[i]
        logits = torch.from_numpy(run(image.numpy()[None]))
        metrics = compute_all_metrics(torch.sigmoid(logits), mask[None], fov=fov[None])
        scores.append(metrics["dice"])
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="the .pt file and the .onnx files to compare")
    parser.add_argument("--photo", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--runs", type=int, default=10, help="timed runs per model and round")
    parser.add_argument("--core", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--data_dir", help="also score every model on the test images in this folder")
    parser.add_argument("--split_file", default="splits/split42.json")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cpu, int8_instructions = cpu_info()
    print(f"{cpu}, INT8 instructions: {int8_instructions or 'none'}")

    times = {}
    memory = {}
    cores = {}
    for path in args.models:
        times[path] = []
        memory[path] = []

    # the models take turns, so a busy moment of the machine does not hit only one of them
    for round_number in range(1, args.rounds + 1):
        for path in args.models:
            with get_context("spawn").Pool(1) as pool:
                round_times, peak, cores[path] = pool.apply(measure, (path, args.photo, args.img_size, args.runs, args.core))
            times[path] += round_times
            memory[path].append(peak)
            print(f"round {round_number}  {os.path.basename(path):<30}{np.median(round_times):>6.0f} ms")

    out = {"cpu": cpu, "int8_instructions": int8_instructions, "img_size": args.img_size,
           "rounds": args.rounds, "runs_per_round": args.runs, "models": {}}
    for path in args.models:
        result = {"file_mb": os.path.getsize(path) / 1e6,
                  "median_ms": float(np.median(times[path])),
                  "fastest_ms": min(times[path]),
                  "p95_ms": float(np.percentile(times[path], 95)),
                  "peak_memory_mb": max(memory[path]),
                  "cores": cores[path]}
        if args.data_dir:
            result["test_dice"] = test_dice(path, args.data_dir, args.split_file, args.img_size)
        out["models"][os.path.basename(path)] = result
        print(f"{os.path.basename(path)}: {result}")

    out_path = os.path.join(args.out_dir, "onnx_timing.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"written {out_path}")


if __name__ == "__main__":
    main()
