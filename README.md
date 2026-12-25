# Wheat Rust Vision Assistant

CS-867 Computer Vision semester project, MS Artificial Intelligence, SEECS, NUST (Fall 2026).
Supervised By: Ms. Hirra Anwar | Course instructor: Dr. Jameel Nawaz Malik | Project By: Marbia Sohail

The project segments wheat rust in field photos and builds an assistant around the segmentation model. Given a photo, it reports whether rust is present, how much of the leaf is infected and where, whether the photo looks like septoria leaf blotch or another wheat disease instead, and how reliable the result is. A language model then explains the result and answers questions, using passages from eight agricultural extension documents with checked citations. The final version runs on a normal laptop CPU (ONNX, int8), with three tabs: classification and advice, segmentation, and chat.

## Pipeline

```
photo ──> segmentation (U-Net + DINOv2, scale-augmented, 768x512) ──> rust mask, severity (% of leaf), location, agreement flag
      └─> disease check (DINOv2, 392x392): healthy / septoria / stripe rust / other wheat disease
                       │
             decision rules (code) ──> measured facts ──> Gemini: description, advice, chat
                                                          ▲            │
                                     RAG (8 documents, top-5 passages) └─> citation and number checks (code)
```

Measured values (diagnosis, severity, location) are written into the report by code. The language model only writes the advice sections and the description, and every cited sentence is checked against the passage it cites.

## Datasets

| Dataset | Use | Content |
|---|---|---|
| NWRD-F (private, not included) | training and main evaluation | 100 field photos, 6016 x 4000, pixel masks of infected leaf area, given split 85/5/10 |
| NWRD (public) | external test only, never used for training | 100 field photos with masks, wide field views, several cameras |
| Wheat Leaf Dataset (Getachew, 2021) | disease-check classifier only | 407 photos: 208 stripe rust, 102 healthy, 97 septoria; Holeta, Ethiopia |
| PlantSeg (Wei et al., 2026), wheat images | external segmentation test (never trained on by the segmenters); training split also used for disease check v2 | in-the-wild web photos with pixel masks: 228 stripe rust, 142 septoria, 6 other wheat diseases |

Wheat Leaf Dataset: H. Getachew, *Wheat Leaf Dataset*, Mendeley Data, V1, 2021. DOI: [10.17632/wgd66f8n6h.1](https://data.mendeley.com/datasets/wgd66f8n6h)

PlantSeg: T. Wei et al., *PlantSeg*, Scientific Data, 2026; Zenodo record [17719108](https://zenodo.org/records/17719108) (CC BY-NC 4.0).

RAG documents: extension guides from NSW DPI (Australia), New Mexico State University, University of Nebraska-Lincoln (two guides), Crop Protection Network, University of Georgia and Washington State University, and one Dawn news report on yellow rust in Pakistan (context only). 84 chunks of 300 words with 60 words overlap.

## Main results

**Segmentation on NWRD-F, grouped 5-fold cross-validation (all 100 photos, bursts kept in one fold)**

| Method | F1 | Notes |
|---|---|---|
| U-Net (ResNet-34), resized 768 x 512 | 0.824 | |
| U-Net, 224 x 224 patches | 0.785 | significantly lower, CI of difference [-0.052, -0.026]; 12x training time |
| DINOv2 ViT-S/14 | 0.816 | |
| SegFormer (MiT-B2) | 0.803 | |
| UPerNet (ConvNeXt-T) | 0.795 | best on the original 10 test photos, last over 100 |
| Average U-Net + DINOv2 | 0.832 | only ensemble significantly better than U-Net, +0.0085 [0.002, 0.014] |

No leakage was found: 0 identical or near-duplicate photos across splits (MD5, difference hash), F1 0.13 against shuffled masks, and the same F1 (0.858) from two independent implementations.

**External test on NWRD (no NWRD photo used for training or thresholds)**

| Method | F1 NWRD-F | F1 NWRD | NWRD photos with rust found |
|---|---|---|---|
| Average U-Net + DINOv2 | 0.831 | 0.247 | 58 % |
| same, zoom 3x at test time | 0.761 | 0.463 | 95 % |
| same, trained with mosaic zoom-out augmentation (final) | 0.828 | 0.395 | 93 % |

The drop on NWRD is mainly a scale problem: NWRD shows wide field views where a rust region is about 100 times smaller (median 0.007 % vs 0.68 % of the photo). Training with mosaics of shrunk NWRD-F photos raises external F1 by +0.127 (CI [0.089, 0.165]) with no significant change on NWRD-F and no extra inference cost.

**Disease check and decision**

- Wheat Leaf Dataset, DINOv2 at 392 x 392, grouped 5-fold CV: accuracy 0.968 [0.951, 0.983]; septoria classified as rust 0 %, healthy as rust 2.9 %.
- NWRD-F whole photos: 99/100 classified as rust (never trained on NWRD-F).
- Healthy-photo rule (disease check healthy >= 0.9 overrules the segmenter), chosen with limits fixed before testing: healthy photos correct 0.696 -> 0.931, NWRD 0.95 -> 0.92, other groups unchanged.

**Assistant (Gemini Flash-Lite + RAG, CPU)**

| Test | Result |
|---|---|
| Knowledge questions with documents (29) | 1.00 correct, citations valid 1.00, mean support 0.90 |
| Same questions without documents | 0.73 |
| Questions not covered by the documents | 3/3 answered "not covered" |
| Off-topic questions declined / on-topic wrongly declined | 1.00 / 0.00 |
| Reports passing all checks | 6/6, 6-11 s each |

Earlier version with Qwen2.5-VL 7B and Qwen2.5 7B on Ollama (GPU): 0.885 correct with documents, 5/6 reports, 27-32 s per report.

**Cost and edge deployment**

| | Value |
|---|---|
| Final segmenter | 47 M parameters, 32 ms per photo (T4), one forward pass per model |
| ONNX int8 segmenters | 50 MB (fp32 190 MB), F1 -0.003 |
| ONNX int8 disease check | 23 MB (fp32 87 MB), same class as PyTorch on 60/60 photos |
| Laptop package | 58 MB, CPU only, no PyTorch |

The int8 models disagree more with each other than the fp32 ones, so the uncertainty cut-off was measured again with the same method (fp32 reproduces the original cut-offs 0.111 / 0.188; int8: 0.842).

**After submission (notebooks 26-32)**

| Experiment | Result |
|---|---|
| Smaller mosaics, camera augmentation, tiled inference (26) | no significant NWRD gain; precision is the limit |
| Stricter threshold 0.7 (27) | NWRD 0.395 -> 0.409, but worse on PlantSeg (-0.012), so the app keeps 0.50 |
| External segmentation test on PlantSeg, 228 stripe-rust photos (28) | F1 0.787 (mean of 5 folds), 0.818 for the deployed model; mosaics +0.015 [0.003, 0.031] |
| Computational cost per 6016 x 4000 photo, same T4 GPU (29) | ours 0.030 s / 258 GFLOPs; NWRD-paper U-Net on 1,457 patches 3.23 s / 35,093 GFLOPs; RDM stage 1 (ViT-Base, 442 patches) 1.13 s / 15,526 GFLOPs (lower bound). CPU: 1.6 s vs 295 s and 91 s |
| Disease check on PlantSeg, then training recipes on Wheat Leaf only (28, 30) | septoria recognised 1-6 %, at most 13 % with recipes: the training data is the limit |
| Disease check v2: 4 classes, Wheat Leaf + PlantSeg training split (31) | held-out PlantSeg accuracy 0.20 -> 0.94 (septoria 0 -> 68 %, other diseases 0 -> 97.5 %, septoria called rust 74 -> 5 %); Wheat Leaf fold 0: 0.94 -> 1.00. 57 PlantSeg test photos near-duplicate to training photos were removed |
| Setting chosen on validation (32) | 1 seed vs 3-seed average and septoria cut-offs 0.30-0.50 all equal on validation; the deployed seed and 0.50 kept |

Accuracy is not compared with the NWRD papers: they trained and tested on NWRD. The cost comparison measures model time on the same hardware (batch 64, fp16; loading and patch cutting excluded); part of the gain comes from working at 768 x 512.

Figures are in `results/figures`.

## Repository structure

```
notebooks/            experiments in the order they were run (Kaggle or Colab)
notebooks/early_pipeline/   first version of the agent (Ollama, GPU)
src/                  wheat_assistant.py (vision tools, RAG, assistant), app_ui.py (Gradio app), wheat_models.py
edge_app/             laptop app (ONNX Runtime + Gemini); models are created by notebook 25
results/figures/      result figures
```

| Notebook | Content |
|---|---|
| 01 | first ten segmentation models at 768 x 512 |
| 02-05 | data audit, 224 patches, leakage audit, F1 protocols, classical baselines, resolution, error analysis |
| 06-10 | 5-fold CV: resize vs patch, four architectures, ensembles and TTA |
| 11-14 | NWRD external test, zoom test, multi-scale, scale-augmented training (final segmenter) |
| 15-17 | NWRD-F patch classifiers, disease check on the Wheat Leaf Dataset |
| 18-19 | computational analysis, severity, uncertainty flag, ONNX export |
| 20-23 | assistant evaluation (Qwen GPU, Gemini CPU), healthy-photo rule, cut-offs for int8 |
| 24-25 | app on a CPU notebook, laptop package |
| 26-27 | after submission: smaller mosaics and camera augmentation; stricter threshold and colour refinement |
| 28-29 | external test on PlantSeg; computational cost against the NWRD papers' methods |
| 30-32 | disease check: training recipes, v2 with 4 classes and PlantSeg training data, setting chosen on validation |

## How to run

The notebooks were run on Kaggle (T4 GPU for training, CPU for notebooks 21-25). Each notebook finds its inputs by folder content, so dataset and output names can differ. Notebooks that build on earlier ones take the earlier notebook's output as an input:

- 06-10 need NWRD-F and `folds.csv` (created in 06)
- 11-14 also need NWRD and the checkpoints from 06 and 09
- 15-19 need the scale-augmented checkpoints from 14; 17 needs the Wheat Leaf Dataset
- 20-25 need the outputs of 14, 17 and 19, the RAG documents, and (21-24) a Gemini API key stored as the secret `GEMINI_API_KEY`
- 26-27 need the outputs of 06, 09 and 14, NWRD-F and NWRD; 28-32 download PlantSeg from Zenodo (Internet on) and use the outputs of 14 and 17 (32 also 31); 29 needs only the model code
- with the output of 31 (or 32) added as an input, notebook 24 uses the 4-class disease check

Training uses fixed seeds; re-running notebook 10 reproduced its results exactly.

### Laptop app

1. Run notebook 25 on Kaggle (CPU) and download `wheat_rust_edge_app.zip`; it contains the app, the three ONNX models, the documents and example photos from the public datasets. For the 4-class disease check, copy `disease_check_v2_int8.onnx` (or the `_seed44_` file) and `disease_check_v2.json` from the output of notebook 31 or 32 into the app's `models` folder; without them the app uses the 3-class check.
2. Install Python 3.10-3.12, then in the unzipped folder: `python -m pip install -r requirements.txt`
3. Put a free Gemini API key (Google AI Studio) in `gemini_api_key.txt`. Without a key the photo analysis still works.
4. Start `start_app.bat` (Windows) or `python app.py`. The first start builds the document index (1-3 minutes); later starts load it.

A separate virtual environment is recommended, because Gradio installs a recent `huggingface-hub`.

## Limitations

- 100 training photos from one camera; masks mark infected leaf area, not pustules or rust type.
- NWRD F1 (0.40) is still below models trained on NWRD itself (0.56 reported for the NWRD baseline); NWRD marks narrow bands around stripes.
- The 4-class disease check recognises 68 % of septoria test photos (79 % with validation photos), on few photos; most others go to "other disease".
- For the disease check, PlantSeg is a held-out test from the same sources as its training data, not an external test.
- Small rust regions (early infection) are often missed (recall about 0.3).
- About 7 % of healthy photos are still flagged as rust.
- Documents are mostly from the USA and Australia.
- Weather-based risk prediction is left for future work.

## Notes on data

NWRD-F is private and is not included in this repository. No NWRD-F photo is sent to the Gemini API; only the measurements are sent as text. Gemini API keys are read from a local file or an environment variable and are not stored in the repository.
