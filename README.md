# Facial skin condition recognition

Upload **Facial_Skin_Conditions.ipynb** to Google Colab and run sections 1–5. The notebook embeds the Python modules and creates its files locally. A GPU runtime is recommended. A CPU works for the smoke test. Free Colab hardware and session duration vary. Disconnecting can erase the datasets, checkpoints and reports. Download the review decisions and results you need before closing the runtime.

### Review the two sources

The notebook fetches the two public datasets directly. [Skin Assessment dataset](https://www.kaggle.com/datasets/jhirshaikh/skin-assessment-dataset) · [Skin Issues dataset](https://www.kaggle.com/datasets/ahmedismaiil/skin-issues-version-2-dataset-balanced)

The supplied pilot reviews a reproducible sample of 48 candidate files per source and target class (192 total, seeded draw 812). It retains 98 images whose facial anatomy is recognizable in the source-labeled acne and wrinkle categories. The review verifies visible anatomy and presentation; source labels have no independent clinical confirmation. The two classes differ visibly in age, framing, image quality and watermark patterns. These shortcuts can inflate measured performance. Images outside these two classes still receive a score.

The proposed labels come from observed directories. Review the metadata samples, source definitions and numbered contact sheets in section 5. Use relative file paths to match any image-level labels in metadata. In section 6 enter reviewed image IDs, any metadata label overrides, and the approved source-to-canonical mapping. Approve only images that show facial skin and whose label fits the intended mutually exclusive task. Mixed anatomy, uncertain labels, multiple competing labels, and unreviewed images should stay excluded. A close crop can make anatomy impossible to establish. Document the reasoning for each included mapping. Distinct conditions may keep separate names. The inventory, review decisions and split audit provide an audit trail. Never reuse row IDs across new inventories without checking their paths.

Both sources must contribute training examples. The split uses stratification by canonical class over independent image groups. Counts can differ from the target fractions when groups vary in size. A pixel hash records exact duplicates. A 64-bit horizontal difference hash links near duplicates within Hamming distance three, including transitive matches. Cross-label groups are excluded. Within-source identical pixel copies are removed after splitting. This method can miss heavily cropped or rotated derivatives. Patient identifiers may be unavailable, so patient independence cannot be guaranteed.

### Train and evaluate

Run the remaining notebook sections in order. The smoke test uses a small actual training/validation subset. The full plan fits a head and then fine-tunes the last three feature blocks of each lightweight backbone. Frozen batch normalization statistics suit small batches. Cross entropy accepts logits; the app converts them to probabilities. Class weighting is configurable. Both architectures use ImageNet V1 weights and their corresponding center-crop/normalization presets. Cropping may omit peripheral skin features.

The validation comparison first admits models within the configured macro-F1 tolerance, then within the accuracy tolerance among those models. Relative model size and median single-image latency break the remaining ties. Reported latency excludes decoding and preprocessing. Selection is fixed before test evaluation. Results describe only the reviewed dataset and split. Confidence scores are uncalibrated. Grad-CAM highlights regions influencing the class score.

### Run the exported app

Extract the final deployment ZIP. From the folder containing app.py, use a fresh Python 3.11 or 3.12 environment and run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

The notebook writes the trained weights, class mapping and model configuration alongside the app in the final ZIP. It pins the runtime's torch and torchvision release pair for deployment. No Kaggle access is needed for inference. The source project can be shared separately from the trained bundle.

### Troubleshooting

- **Kaggle access** — open both dataset pages in your account and accept any terms. For authenticated access configure the Colab secrets described in section 3, grant notebook access, and retry the download.
- **Empty inventory or missing class** — inspect metadata.csv, directories.csv and unreadable.csv. Verify the review IDs and source labels. Review more independent images for classes with fewer than three groups.
- **Colab import errors** — use a fresh runtime with a matching torch and torchvision pair. Run setup first. Restart once if Colab requests it, then rerun from the beginning.
- **Memory exhaustion** — halve the batch size, then reduce input size. Start a fresh experiment run with consistent settings. The loader decodes on demand.
- **Missing weights** — allow access to the torchvision model download host and repeat the preflight cell.
- **Upload or model error** — use a JPEG/PNG within the displayed limits and keep all three trained artifact files from the same deployment ZIP together.

Educational demonstration only. Predictions are not medical advice. A qualified clinician should assess skin concerns.

