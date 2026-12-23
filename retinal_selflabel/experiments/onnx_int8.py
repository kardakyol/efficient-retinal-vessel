"""Export a trained model to ONNX, quantise it to INT8 and score every version on the test images.

python -m retinal_selflabel.experiments.onnx_int8 --weights outputs/models/nondet_split42_seed42_r0_lossmask.pt --out_dir outputs/onnx
"""
import argparse
import json
import os

import numpy as np
import torch

from retinal_selflabel.core.datasets import RetinalVesselDataset, feature_discovery, load_split, transform_images
from retinal_selflabel.core.loaders import DataLoader
from retinal_selflabel.core.models import create_loss, create_model
from retinal_selflabel.core.train import evaluate

CPU = torch.device("cpu")


def export(model, path, img_size):
    example = torch.rand(1, 3, img_size, img_size)
    torch.onnx.export(model.eval(), (example,), path, input_names=["image"], output_names=["logits"],
                      opset_version=18, dynamo=True, external_data=False)


# lets evaluate() score an ONNX file with the same code as the PyTorch model
class OnnxModel(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        import onnxruntime as ort
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def forward(self, images):
        return torch.from_numpy(self.session.run(None, {"image": images.numpy()})[0])


# hands the images to the calibrator, one range at a time
class CalibrationImages:
    def __init__(self, images):
        self.images = images
        self.set_range(0, len(images))

    def __len__(self):
        return len(self.images)

    def set_range(self, start_index, end_index):
        self.items = iter([{"image": x} for x in self.images[start_index:end_index]])

    def get_next(self):
        return next(self.items, None)


# ONNX Runtime also lists the output of the model among the inner values. The ONNX format has no place for it
# there, and Qualcomm's AI Hub refuses the file because of it
def remove_double_entries(path):
    import onnx
    model = onnx.load(path)
    names = [x.name for x in model.graph.input] + [x.name for x in model.graph.output]
    for entry in list(model.graph.value_info):
        if entry.name in names:
            model.graph.value_info.remove(entry)
    onnx.save(model, path)


def quantise(source, target, images, method):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    prepared = f"{target}.prepared"
    quant_pre_process(source, prepared)
    # the calibrator would otherwise keep every activation of every image in memory, over 10 GB for
    # 63 images of 512 x 512. With a stride of one image it only keeps their ranges
    options = {"CalibStridedMinMax": 1}
    if method == "Percentile":
        options["CalibPercentile"] = 99.99
    quantize_static(prepared, target, CalibrationImages(images), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    calibrate_method=getattr(CalibrationMethod, method), extra_options=options)
    os.remove(prepared)
    remove_double_entries(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="state dict written by headline_fixed_split --save_models")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--split_file", default="splits/split42.json")
    parser.add_argument("--img_size", type=int, default=512)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train, val, test = load_split(feature_discovery(args.data_dir), args.split_file)
    data = {name: RetinalVesselDataset(part, transform=transform_images("validation", args.img_size), return_fov=True)
            for name, part in (("train", train), ("val", val), ("test", test))}
    model = create_model("unet", "resnet34", None, 3, 1)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))

    @torch.inference_mode()
    def dice(candidate, part):
        return evaluate(candidate, DataLoader(data[part], batch_size=1), create_loss(), CPU)["dice"]

    fp32, int8 = os.path.join(args.out_dir, "vessel_fp32.onnx"), os.path.join(args.out_dir, "vessel_int8.onnx")
    export(model, fp32, args.img_size)

    # calibration needs the training images, not their labels. The method is chosen on the validation images
    images = [data["train"][i][0].numpy()[None] for i in range(len(train))]
    candidates = {m: os.path.join(args.out_dir, f"vessel_int8_{m}.onnx") for m in ("MinMax", "Percentile")}
    val_dice = {}
    for method, path in candidates.items():
        quantise(fp32, path, images, method)
        val_dice[method] = dice(OnnxModel(path), "val")
    best = max(val_dice, key=val_dice.get)
    os.replace(candidates.pop(best), int8)
    for path in candidates.values():
        os.remove(path)

    result = {"weights": os.path.basename(args.weights), "calibration_images": len(images), "calibration_method": best,
              "val_dice": {"fp32": dice(OnnxModel(fp32), "val"), **{f"int8_{k}": v for k, v in val_dice.items()}},
              "test_dice": {"pytorch": dice(model, "test"), "fp32": dice(OnnxModel(fp32), "test"),
                            "int8": dice(OnnxModel(int8), "test")},
              "size_mb": {"fp32": os.path.getsize(fp32) / 1e6, "int8": os.path.getsize(int8) / 1e6}}
    with open(os.path.join(args.out_dir, "onnx_int8.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
