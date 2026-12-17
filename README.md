# Full-INT8 Quantization of SegFormer-B0

An end-to-end quantization pipeline for **transformer-based semantic segmentation** on ADE20K. The project starts from NVIDIA's pretrained SegFormer-B0, investigates quantization-sensitive operations, applies quantization-aware training (QAT), and exports a fully integer TFLite model for edge deployment.

The goal is to reduce model storage while preserving segmentation accuracy and the original network architecture, without relying on floating-point inference operators in the exported graph.

## Results at a glance

| **Model size** | **Compression** | **mIoU retained** | **Parameters** |
| :---: | :---: | :---: | :---: |
| **71.33% smaller** | **3.49×** | **95.05%** | **Unchanged** |
| 15.037 → 4.312 MB | FP32 / INT8 size | 35.9422% → 34.1635% | 3.75 M |

### Final benchmark

Both models were evaluated on the same **2,000 ADE20K validation images** (448,102,043 valid pixels), with identical preprocessing and evaluation rules.

| Metric | Original FP32 | Full INT8 (TFLite) | Change |
| :--- | ---: | ---: | ---: |
| Parameters | 3,752,694 | 3,752,694 | 0% |
| File size (bytes) | 15,036,944 | 4,311,832 | −71.33% |
| File size (MB) | 15.037 | 4.312 | −71.33% |
| File size (MiB) | 14.340 | 4.112 | −71.33% |
| GMACs | 8.3878 | 8.3878 | 0% |
| GOPs (2 operations/MAC) | 16.7756 | 16.7756 | 0% |
| **mIoU (%)** | **35.9422** | **34.1635** | **−1.7787 pp** |
| mAcc (%) | 46.6618 | 43.8422 | −2.8196 pp |
| aAcc (%) | 77.4571 | 76.3189 | −1.1381 pp |
| mDice (%) | 49.4681 | 47.3453 | −2.1228 pp |
| mPrecision (%) | 56.3707 | 56.8302 | +0.4595 pp |
| fwIoU (%) | 64.8071 | 63.0647 | −1.7424 pp |

mIoU (mean Intersection over Union) is the primary segmentation metric. Accuracy differences are reported in percentage points (pp). File sizes compare the actual FP32 weights and INT8 TFLite files. MAC counts cover convolution, linear layers and matrix multiplication; they exclude non-linear operations, normalization, resizing and memory access.

### Final deployment model

| Property | Value |
| :--- | :--- |
| Format | TFLite / LiteRT |
| Input | INT8, `[1, 512, 512, 3]` (NHWC) |
| Output | INT8, `[1, 128, 128, 150]` (class logits, NHWC) |
| Operators | 627 operators across 18 types |
| Tensor data types | 764 INT8 tensors, 116 INT32 tensors |

The graph uses INT8 tensors for quantized computation and INT32 where required (e.g. bias and supporting integer tensors). No pruning or reduction in logical parameter count was applied.

## Dataset and evaluation

- **Dataset:** ADE20K (ADEChallengeData2016), 150 semantic classes.
- **Training:** 20,210 images.
- **Validation:** 2,000 images.
- **Model:** SegFormer-B0 (MiT-B0 encoder and MLP segmentation decoder), pretrained on ADE20K.
- **Preprocessing:** RGB images resized to 512 × 512 and normalized using the original model configuration.
- **Evaluation:** resize logits to the original annotation resolution using bilinear interpolation, then select the predicted class at each pixel. Ignore raw label 0 and map labels 1–150 to class indices 0–149.

## Quantization workflow

```mermaid
flowchart TD
    A["Verify dataset and FP32 baseline"] --> B["Inspect graph and insert fake quantizers"]
    B --> C["Calibrate activation ranges"]
    C --> D["Sensitivity analysis"]
    C --> E["AdaRound weight initialization"]
    D --> F["Compare and select initialization"]
    E --> F
    F --> G["Quantization-aware training"]
    G --> H["Export and verify FP32 ONNX"]
    G -. Optional experiment .-> K["QAT + knowledge distillation"]
    H --> I["Convert and verify FP32 SavedModel / TFLite"]
    I --> J["Independent Full INT8 conversion"]
    J --> L["Audit integer graph and numerical parity"]
    L --> M["Benchmark on all 2,000 validation images"]
```

| Stage | Source code | Purpose |
| :--- | :--- | :--- |
| 1. Baseline | [00_verify_ade20k.py](00_verify_ade20k.py), [01_benchmark_ade20k.py](01_benchmark_ade20k.py) | Verify checkpoint provenance, image-label pairs, class mapping and FP32 accuracy. |
| 2. Graph preparation | [02_inspect_quantization_graph.py](02_inspect_quantization_graph.py), [02a_prepare_qat_segformer.py](02a_prepare_qat_segformer.py) | Inspect operators and MACs, then insert 667 fake quantizers across the network. Verify numerical equivalence when fake quantization is disabled. |
| 3. Calibration and analysis | [03_calibrate_activations.py](03_calibrate_activations.py), [03a_attention_sensitivity.py](03a_attention_sensitivity.py) | Estimate INT8 scales and zero points from training images, then measure the sensitivity of individual operation groups. |
| 4. Weight initialization | [03d_adaround_segformer_init.py](03d_adaround_segformer_init.py), [04_pretrain_validation.py](04_pretrain_validation.py) | Optimize weight rounding for convolution and linear layers using AdaRound. Compare against conventional round-to-nearest (RNE) on validation data and select the better initialization. |
| 5. Training | [05b_train_qat_segformer.py](05b_train_qat_segformer.py) | Fine-tune weights with fixed quantization ranges and fake-quantized forward passes. Select the best checkpoint by validation mIoU. |
| 6. ONNX export | [06_export_onnx.py](06_export_onnx.py) | Remove fake quantizers while preserving trained FP32 master weights. Export static ONNX and verify outputs against PyTorch. |
| 7. TFLite conversion | [07a_diagnose_segformer_int8.py](07a_diagnose_segformer_int8.py), [07b_convert_litert_int8_strict.py](07b_convert_litert_int8_strict.py), [07c_quantize_verified_savedmodel.py](07c_quantize_verified_savedmodel.py) | Diagnose conversion errors, obtain a verified floating-point representation, then perform independent full-integer quantization. |
| 8. Verification | [08_audit_full_int8.py](08_audit_full_int8.py), [08b_numerical_parity.py](08b_numerical_parity.py) | Audit the deployed graph, tensor types and quantization metadata; compare outputs across formats and runtime implementations. |
| 9. Final benchmark | [09_benchmark_ade20k.py](09_benchmark_ade20k.py) | Compare the original FP32 and deployed INT8 models on the same validation split, including overall and per-class metrics. |

`05d_train_qat_segformer_kd.py` implements an additional QAT + knowledge distillation (KD) experiment using the original FP32 model as a teacher. It supervises logits, intermediate features, attention and normalization outputs. The current ONNX exporter explicitly requires the completed QAT-only checkpoint from `05b`; the final results above should not be attributed to KD.

`07_convert_litert_int8.py` preserves the earlier conversion attempt, and `01_fix_saved_miou.py` corrects an earlier benchmark's IoU calculation directly from the saved confusion matrices.

## Key technical findings

### 1. LayerNorm was more sensitive than attention

Before QAT, a controlled experiment on the same 256 validation images measured the effect of enabling fake quantization for different operation groups.

| Fake-quantization configuration | mIoU (%) | Δ vs. FP32 (pp) |
| :--- | ---: | ---: |
| FP32 | 32.728 | — |
| Attention group only | 32.790 | +0.062 |
| LayerNorm group only | 26.829 | −5.899 |
| All groups | 26.110 | −6.618 |
| All groups except LayerNorm | 31.542 | −1.186 |

Attention here includes Q/K/V tensors, attention scores, Softmax and context outputs; linear layers are evaluated separately. These are subset experiments, not directly comparable to the final 2,000-image benchmark.

LayerNorm computes a reciprocal square root (RSQRT) of variance plus a small constant. Quantization errors near zero can be strongly amplified by this operation. Calibration diagnostics observed up to **23.44% clipping** at an RSQRT output and **4.30% zero values** in one variance-plus-epsilon tensor after fake quantization. This identifies a numerical precision concern for hardware deployment rather than a universal rule about transformer quantization.

### 2. Conversion errors must be separated from quantization errors

The initial ONNX-to-TFLite conversion produced unexpectedly different predictions, even before INT8 quantization. The numerical debugging process isolated the format conversion from integer quantization:

| Check on the same four images | Initial conversion | Verified two-step conversion |
| :--- | ---: | ---: |
| ONNX vs. FP32 TFLite prediction agreement | 17.17% | 100% |
| ONNX vs. INT8 TFLite prediction agreement | ~20.22% | ~85.96% |
| ONNX vs. INT8 normalized MSE (NMSE) | 4.633 | 0.119 |

The corrected process first verifies the FP32 SavedModel and TFLite outputs, then quantizes the verified SavedModel independently with a representative training dataset. Prediction agreement measures matching predicted classes between models, not accuracy against ground-truth labels. The exact converter-level root cause was not established.

The training-time fake quantization ranges are **not** carried into the clean ONNX graph; the final converter recalibrates them. Accordingly, successful QAT or a structural INT8 audit alone is insufficient: numerical verification and full dataset evaluation remain necessary.

## Reading the implementation

Start with these four shared modules for reusable logic rather than reading every script in sequence.

| Module | Responsibility |
| :--- | :--- |
| [segformer_qat_common.py](segformer_qat_common.py) | Model loading, fake quantization, graph instrumentation, and model restoration for export. |
| [segformer_stage03_common.py](segformer_stage03_common.py) | Calibration utilities, quantization-grid checks, dataset loading, and segmentation metrics. |
| [segformer_train_common.py](segformer_train_common.py) | QAT and KD training loops, diagnostics, validation, and checkpoint management. |
| [segformer_final_common.py](segformer_final_common.py) | LiteRT inference, provenance checks, numerical comparisons, and benchmark statistics. |

### Conversion and audit helpers

The `legacy_segformer_conversion/` directory contains reusable ONNX graph-rewriting, conversion and FlatBuffer inspection routines imported by the main pipeline. Keep these four files in this directory:

| Helper module | Responsibility |
| :--- | :--- |
| [07c_fix_remaining.py](legacy_segformer_conversion/07c_fix_remaining.py) | Probe and freeze resize shapes, fuse exact GELU patterns, migrate reduction axes to the newer ONNX opset, and check numerical parity after graph rewrites. |
| [07d_segformer_fast.py](legacy_segformer_conversion/07d_segformer_fast.py) | Reusable LiteRT interpreter initialization, conversion timeout handling and numerical verification. |
| [07e_segformer_identity_resize.py](legacy_segformer_conversion/07e_segformer_identity_resize.py) | Verify that a redundant decoder resize preserves its values before removing it; manage converter subprocess execution. |
| [08_audit_full_int8_six.py](legacy_segformer_conversion/08_audit_full_int8_six.py) | Inspect actual TFLite FlatBuffer operators, tensor types, quantization parameters and graph constraints. |

These modules are reused through their helper functions, so the primary entry points remain the numbered scripts in the repository root. The main conversion retains the original concatenation structure and verifies graph rewrites numerically rather than approximating GELU or changing the model architecture.

## Running the pipeline

The scripts are standalone Python command-line tools. Main dependencies include PyTorch, Hugging Face Transformers, NumPy, Pillow, ONNX, ONNX Runtime, TensorFlow, onnx2tf and AI Edge LiteRT (with the TensorFlow or TFLite FlatBuffer schema for graph inspection). Use compatible versions of the training and conversion toolchains.

The main pipeline scripts are in the repository root, with the conversion helpers in their own subdirectory:

```text
<repository>/
├── README.md
├── 00_verify_ade20k.py
├── ...
├── 09_benchmark_ade20k.py
├── segformer_qat_common.py
├── segformer_stage03_common.py
├── segformer_train_common.py
├── segformer_final_common.py
└── legacy_segformer_conversion/
    ├── 07c_fix_remaining.py
    ├── 07d_segformer_fast.py
    ├── 07e_segformer_identity_resize.py
    └── 08_audit_full_int8_six.py
```

Prepare the pretrained model directory with `config.json`, `model.safetensors`, and `preprocessor_config.json`, along with ADEChallengeData2016:

```text
ADEChallengeData2016/
├── images/
│   ├── training/
│   └── validation/
└── annotations/
    ├── training/
    └── validation/
```

Start by validating the model and dataset:

```bash
python 00_verify_ade20k.py \
  --model /path/to/segformer-b0 \
  --data /path/to/ADEChallengeData2016 \
  --output runs/00_data
```

This produces `training.jsonl`, `validation.jsonl`, and `00_audit.json`. Use the resulting manifests and checkpoints as inputs to the following stages. Each script provides its arguments via `--help`, for example:

```bash
python 03_calibrate_activations.py --help
python 05b_train_qat_segformer.py --help
python 09_benchmark_ade20k.py --help
```

### Main generated artifacts

| Artifact (inside the corresponding stage's output directory) | Contents |
| :--- | :--- |
| `02_graph_audit.json` | Original graph, parameters and MAC estimates |
| `03_calibration_report.json` | Calibration ranges, quantizer coverage and error diagnostics |
| `03a_sensitivity.csv` | Operation-group sensitivity results |
| `04_selected_state_dict.pt` | Selected QAT initialization |
| `05b_qat_best_state_dict.pt`, `05b_report.json` | Best QAT checkpoint and training results |
| `06_model.onnx`, `06_export_report.json` | Verified static ONNX export and export report |
| `verified_full_integer_quant.tflite` | Final Full INT8 model |
| `07_conversion_report.json` | Conversion and numerical checks |
| `08_audit_report.json`, `08_operators.csv`, `08_tensors.csv` | Integer graph structure and operator/tensor inventories |
| `08b_report.json` | Cross-format numerical comparisons |
| `09_report.json`, `09_metric_comparison.csv` | Final benchmark and FP32-to-INT8 comparison |
| `09_class_comparison.csv` | Performance of individual semantic classes |

### Reproducibility notes

- The source code is separate from the pretrained weights, dataset, trained checkpoints, generated reports and final model.
- The conversion and graph-audit stages import the helper modules in `legacy_segformer_conversion/`. Keep their directory structure intact. Stage 7c accepts the independently verified FP32 SavedModel as input.
- Generated manifests include absolute paths, and the scripts check SHA-256 hashes across stages. Generate the manifests locally and retain matching artifacts.
- The reported accuracy is on a validation split also used for model selection, not an independent test set. NPU compatibility and hardware latency improvements have not been established by the reported experiment.

## Technology stack

**Model optimization:** INT8 quantization, AdaRound, QAT, sensitivity analysis, knowledge distillation (experimental branch)  
**Frameworks:** PyTorch · Hugging Face Transformers · TensorFlow · ONNX Runtime · LiteRT  
**Validation:** operator/tensor auditing, numerical parity, provenance checks, semantic segmentation metrics

Experimental figures are taken from the accompanying technical report, *Quantize SegFormer-B0*.
# quantize_segformer_b0
