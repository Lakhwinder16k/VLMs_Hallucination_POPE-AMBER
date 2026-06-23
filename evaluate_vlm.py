import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    InstructBlipForConditionalGeneration,
    InstructBlipProcessor,
    LlavaNextForConditionalGeneration,
)

MODELS = {
    "instructblip-flan": {
        "id": "Salesforce/instructblip-flan-t5-xl",
        "family": "instructblip",
    },
    "instructblip-vicuna": {
        "id": "Salesforce/instructblip-vicuna-7b",
        "family": "instructblip",
    },
    "llava-mistral": {
        "id": "llava-hf/llava-v1.6-mistral-7b-hf",
        "family": "llava",
    },
    "llava-vicuna": {
        "id": "llava-hf/llava-v1.6-vicuna-7b-hf",
        "family": "llava",
    },
}

POPE_FILES = {
    "random": "coco_pope_random.json",
    "popular": "coco_pope_popular.json",
    "adversarial": "coco_pope_adversarial.json",
}


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_pope():
    examples = []

    for subset, filename in POPE_FILES.items():
        path = Path("POPE/output/coco") / filename
        records = read_jsonl(path)

        if len(records) != 3000:
            raise ValueError(f"{path} contains {len(records)}, expected 3000")

        for record in records:
            examples.append({
                "key": f"{subset}:{record['question_id']}",
                "question_id": record["question_id"],
                "subset": subset,
                "type": "object-existence",
                "image": record["image"],
                "question": record["text"],
                "label": record["label"].lower(),
                "image_path": str(
                    Path("data/coco_val2014") / record["image"]
                ),
            })

    return examples


def load_amber():
    query_path = Path(
        "AMBER/data/query/query_discriminative-attribute.json"
    )
    annotation_path = Path("AMBER/data/annotations.json")

    queries = json.loads(query_path.read_text(encoding="utf-8"))
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))

    labels = {
        annotation["id"]: annotation
        for annotation in annotations
        if annotation.get("type", "").startswith(
            "discriminative-attribute"
        )
    }

    examples = []

    for query in queries:
        annotation = labels.get(query["id"])

        if annotation is None:
            raise ValueError(f"Missing annotation for ID {query['id']}")

        examples.append({
            "key": f"attribute:{query['id']}",
            "question_id": query["id"],
            "subset": "attribute",
            "type": annotation["type"],
            "image": query["image"],
            "question": query["query"],
            "label": annotation["truth"].lower(),
            "image_path": str(Path("AMBER/image") / query["image"]),
        })

    if len(examples) != 7628:
        raise ValueError(
            f"Loaded {len(examples)} AMBER questions, expected 7628"
        )

    return examples


def parse_yes_no(text):
    matches = re.findall(r"\b(yes|no)\b", text.lower())
    return matches[-1] if matches else "unknown"


def load_model(model_name):
    specification = MODELS[model_name]

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    if specification["family"] == "instructblip":
        processor = InstructBlipProcessor.from_pretrained(
            specification["id"]
        )
    else:
        processor = AutoProcessor.from_pretrained(
            specification["id"]
        )

    common_arguments = {
        "quantization_config": quantization,
        "device_map": "auto",
        "dtype": torch.float16,
        "low_cpu_mem_usage": True,
    }

    if specification["family"] == "instructblip":
        model = InstructBlipForConditionalGeneration.from_pretrained(
            specification["id"],
            **common_arguments,
        )
    else:
        model = LlavaNextForConditionalGeneration.from_pretrained(
            specification["id"],
            **common_arguments,
        )

    model.eval()
    return specification, processor, model


def prepare_inputs(specification, processor, image, question, device):
    question = f"{question.strip()} Answer only yes or no."
    if specification["family"] == "instructblip":
        inputs = processor(
            images=image,
            text=question,
            return_tensors="pt",
        )
    else:
        conversation = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }]

        prompt = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )

        inputs = processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        )
        
    if (
        specification["family"] == "instructblip"
        and inputs["pixel_values"].ndim == 5
        and inputs["pixel_values"].shape[1] == 1
    ):
        inputs["pixel_values"] = inputs["pixel_values"].squeeze(1)

    moved_inputs = {}

    for name, tensor in inputs.items():
        if tensor.is_floating_point():
            moved_inputs[name] = tensor.to(
                device=device,
                dtype=torch.float16,
            )
        else:
            moved_inputs[name] = tensor.to(device)

    return moved_inputs


def generate_answer(
    specification,
    processor,
    model,
    image,
    question,
):
    inputs = prepare_inputs(
        specification,
        processor,
        image,
        question,
        model.device,
    )

    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=10,
        )

    if specification["family"] == "llava":
        output = output[:, input_length:]

    return processor.batch_decode(
        output,
        skip_special_tokens=True,
    )[0].strip()


def calculate_metrics(rows):
    valid = [
        row for row in rows
        if row["prediction"] in {"yes", "no"}
    ]

    tp = sum(
        row["prediction"] == "yes" and row["label"] == "yes"
        for row in valid
    )
    tn = sum(
        row["prediction"] == "no" and row["label"] == "no"
        for row in valid
    )
    fp = sum(
        row["prediction"] == "yes" and row["label"] == "no"
        for row in valid
    )
    fn = sum(
        row["prediction"] == "no" and row["label"] == "yes"
        for row in valid
    )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return {
        "samples": len(rows),
        "valid": len(valid),
        "unknown": len(rows) - len(valid),
        "accuracy": (tp + tn) / len(valid) if valid else 0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": (
            fp / (fp + tn) if fp + tn else 0
        ),
        "yes_ratio": (
            sum(row["prediction"] == "yes" for row in valid)
            / len(valid)
            if valid else 0
        ),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def create_summary(rows):
    groups = defaultdict(list)
    groups["overall"] = rows

    for row in rows:
        groups[f"subset:{row['subset']}"].append(row)
        groups[f"type:{row['type']}"].append(row)

    return {
        name: calculate_metrics(group)
        for name, group in sorted(groups.items())
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--benchmark",
        choices=["pope", "amber"],
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only for smoke tests.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    examples = load_pope() if args.benchmark == "pope" else load_amber()

    if args.limit:
        examples = examples[:args.limit]

    run_directory = (
        args.output_dir / args.benchmark / args.model
    )
    run_directory.mkdir(parents=True, exist_ok=True)

    predictions_path = run_directory / "predictions.jsonl"
    summary_path = run_directory / "summary.json"

    completed = set()

    if predictions_path.exists():
        completed = {
            row["key"]
            for row in read_jsonl(predictions_path)
        }

    pending = [
        example for example in examples
        if example["key"] not in completed
    ]

    print(f"Total examples: {len(examples)}")
    print(f"Previously completed: {len(completed)}")
    print(f"Pending: {len(pending)}")

    specification, processor, model = load_model(args.model)

    with predictions_path.open(
        "a",
        encoding="utf-8",
        buffering=1,
    ) as output_file:
        for index, example in enumerate(pending, start=1):
            image_path = Path(example["image_path"])

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            with Image.open(image_path) as opened_image:
                image = opened_image.convert("RGB")

            start = time.perf_counter()

            raw_answer = generate_answer(
                specification,
                processor,
                model,
                image,
                example["question"],
            )

            prediction = parse_yes_no(raw_answer)

            result = {
                **example,
                "model": args.model,
                "model_id": specification["id"],
                "prediction": prediction,
                "raw_answer": raw_answer,
                "correct": prediction == example["label"],
                "seconds": round(
                    time.perf_counter() - start,
                    4,
                ),
            }

            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            print(
                f"{index}/{len(pending)} "
                f"id={example['question_id']} "
                f"label={example['label']} "
                f"prediction={prediction}"
            )

    rows = read_jsonl(predictions_path)

    report = {
        "benchmark": args.benchmark,
        "model": args.model,
        "model_id": specification["id"],
        "quantization": "4-bit NF4 with float16 computation",
        "decoding": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 10,
        },
        "metrics": create_summary(rows),
    }

    summary_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"Saved results to: {run_directory}")


if __name__ == "__main__":
    main()