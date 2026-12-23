# how long does one image take on a real Qualcomm RB3 Gen 2 board, and is the mask still as good?
# Qualcomm hosts the board, AI Hub runs the model on it, https://workbench.aihub.qualcomm.com
# the token of a free account is read from the environment variable QAI_HUB_API_TOKEN

import argparse, json, os

import numpy as np
import qai_hub as hub
import torch

from retinal_selflabel.core.datasets import RetinalVesselDataset, feature_discovery, load_split, transform_images
from retinal_selflabel.core.utils import compute_all_metrics

BOARD = "Dragonwing RB3 Gen 2 Vision Kit"


# the images as the model expects them, each with a batch dimension in front
def input_arrays(data):
    arrays = []
    for i in range(len(data)):
        image = data[i][0]
        arrays.append(image.numpy()[None])
    return arrays


# AI Hub makes its own INT8 model. It sees the training images, but not their labels
def quantise(client, fp32_path, train_images):
    job = client.submit_quantize_job(model=fp32_path, calibration_data={"image": train_images},
                                     weights_dtype=hub.QuantizeDtype.INT8, activations_dtype=hub.QuantizeDtype.INT8)
    return job.get_target_model()


# translates the model for the board
def compile_model(client, model, runtime, img_size):
    job = client.submit_compile_job(model=model, device=hub.Device(BOARD), options=f"--target_runtime {runtime}",
                                    input_specs={"image": (1, 3, img_size, img_size)})
    return job.get_target_model()


# runs every test image on the CPU or on the NPU of the board
def run_on_board(client, model, unit, test_images):
    job = client.submit_inference_job(model=model, device=hub.Device(BOARD), inputs={"image": test_images},
                                      options=f"--compute_unit {unit}", profile=True)
    outputs = job.download_output_data()
    if outputs is None:
        raise RuntimeError(f"the board did not run the model, see {job.url}")
    logits = list(outputs.values())[0]
    return logits, job.download_profile()


# Dice on the test images, scored like everywhere else in this repo
def mean_dice(logits, test_data):
    scores = []
    for i in range(len(test_data)):
        image, mask, fov = test_data[i]
        probabilities = torch.sigmoid(torch.from_numpy(logits[i]))
        metrics = compute_all_metrics(probabilities, mask[None], fov=fov[None])
        scores.append(metrics["dice"])
    return float(np.mean(scores))


# AI Hub gives the time of every run in microseconds
def summarise(profile):
    times = sorted(profile["execution_summary"]["all_inference_times"])

    # how many layers ran on the CPU and how many on the NPU
    layers = {}
    for layer in profile["execution_detail"]:
        unit = layer["compute_unit"]
        layers[unit] = layers.get(unit, 0) + 1

    return {"runs": len(times),
            "median_ms": float(np.median(times)) / 1000,
            "p95_ms": times[int(0.95 * len(times))] / 1000,
            "slowest_ms": times[-1] / 1000,
            "layers": layers}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", required=True, help="the 32-bit file written by onnx_int8")
    parser.add_argument("--int8", required=True, help="the INT8 file written by onnx_int8")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--split_file", default="splits/split42.json")
    parser.add_argument("--img_size", type=int, default=512)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train, val, test = load_split(feature_discovery(args.data_dir), args.split_file)
    transform = transform_images("validation", args.img_size)
    train_data = RetinalVesselDataset(train, transform=transform, return_fov=True)
    test_data = RetinalVesselDataset(test, transform=transform, return_fov=True)
    test_images = input_arrays(test_data)

    # verbose shows where a job is, it can wait some minutes for the board
    client = hub.Client(hub.ClientConfig(api_token=os.environ["QAI_HUB_API_TOKEN"], verbose=True))

    # tflite is the old name of LiteRT
    fp32_model = compile_model(client, args.fp32, "tflite", args.img_size)
    int8_model = compile_model(client, quantise(client, args.fp32, input_arrays(train_data)), "tflite", args.img_size)
    onnx_int8_model = compile_model(client, args.int8, "onnx", args.img_size)

    # name, model, the part of the chip that does the work
    setups = [("32-bit on the CPU", fp32_model, "cpu"),
              ("INT8 on the CPU", int8_model, "cpu"),
              ("INT8 on the NPU", int8_model, "npu"),
              ("INT8 file of onnx_int8 on the CPU", onnx_int8_model, "cpu")]

    out = {"board": BOARD, "img_size": args.img_size, "test_images": len(test_data), "setups": {}}
    for name, model, unit in setups:
        logits, profile = run_on_board(client, model, unit, test_images)
        result = {"test_dice": mean_dice(logits, test_data), **summarise(profile)}
        out["setups"][name] = result
        print(f"{name}: {result}")

        # written after every setup, so a failed job does not cost the ones before it
        with open(os.path.join(args.out_dir, "board_timing.json"), "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
