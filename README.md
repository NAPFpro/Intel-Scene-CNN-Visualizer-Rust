# Intel Scene CNN — Interactive AI Pipeline Visualizer (Pure Rust + Keras)

An interactive desktop application written in **100% Pure Rust** (`eframe` / `egui`) that visualizes how a **Convolutional Neural Network (CNN)** classifies natural and urban scenes from the **Intel Image Classification** dataset (*Buildings, Forest, Glacier, Mountain, Sea, Street*)—complete with live 60 FPS animations and standalone incremental fine-tuning.

Once the base `.keras` model is exported to the lightweight `.rcnn` binary format and embedded into the binary, the compiled `.exe` runs **completely standalone with zero Python or TensorFlow dependencies** on the target machine.

---

## Demo Video

> **Replace the placeholder below with your demo video** (see upload note after this file).

<!-- Paste your GitHub-uploaded video link below (just drag & drop your .mp4 into GitHub's README editor!) -->

https://github.com/user-attachments/assets/b5325654-bf08-4ba8-bb12-dd147812070c

<!-- Or, if you commit a video/GIF file directly inside the repository (e.g., assets/demo.mp4): -->
<!-- <video src="./assets/demo.mp4" controls width="100%"></video> -->

---

## Key Features

- **Animated CNN & Pooling Pipeline:** Watch image features flow step-by-step from `Input (150×150×3 BGR)` → `Conv2D` (*Viridis* 4×4 feature map montages) → `MaxPooling2D` (*Plasma* downsampled maps) → `Flatten`.
- **Live Kernel & Pooling Microscope:** Inspect the active layer mathematically in real time with a sliding `3×3` convolution kernel (`∑(x·w)+b → ReLU`) or `2×2` MaxPooling selector (`MAX` highlight & 75% spatial reduction).
- **Live Neural Network Simulation:** Real trained weights drive glowing signal orbs propagating through `Flatten → Dense (ReLU) → Output (Softmax)` with hoverable neuron activation tooltips.
- **Single-File Standalone `.exe`:** The `.rcnn` model is embedded at compile time (`include_bytes!`), requiring no Python environment on end-user PCs.
- **Interactive Training & Auto Bulk Train (`seg_test`):**
  - Manual validation mode (`[1]–[6]` shortcuts, balanced class iteration counter, `Ctrl+Z` undo).
  - **Auto Bulk Train** mode with custom iterations per class, live validation accuracy, elapsed time & adaptive ETA, and stage-by-stage training powered by **Experience Replay**, **Hard-Example Weighting**, **Persistent Adam**, and multi-core **Last-Conv2D + Dense** backpropagation.
  - Export stage-by-stage training reports to **`.TXT`**, **`.CSV`**, or **`.JSON`**.

---

## Repository Structure

```text
CNN_interaktif---Copy/
├── src/
│   ├── main.rs                    # Pure Rust CNN engine, Adam fine-tuner, & 60 FPS egui visualizer
│   └── export_keras_to_rcnn.py    # One-time converter from .keras to optimized .rcnn binary
├── CNN image clasification.py     # Base 3-block CNN training script in Python (TensorFlow/Keras)
├── model_intel_cnn.keras          # Trained Keras model
├── model_intel.rcnn               # Converted binary model (embedded into the Rust executable)
├── Cargo.toml
└── Cargo.lock
