# 📄 Smart Document Scanner

A Computer Vision project that automatically detects a document in a photograph, corrects perspective distortion, and produces a clean, flat, high-contrast scan — similar to mobile scanner apps like CamScanner or Adobe Scan.

Built using **Python** and **OpenCV** as part of the Computer Vision course (CSE3010) at VIT Bhopal.

---

## 🎯 Problem Statement

When we photograph documents (notes, receipts, forms) with a phone, the result is almost never a clean flat image — it's skewed, angled, and unevenly lit. Reading or archiving such photos is inconvenient. This project solves that with a classical Computer Vision pipeline.

---

## 🧠 How It Works

The pipeline has 5 stages:

```
Input Photo
    │
    ▼
[1] Grayscale + Gaussian Blur       ← noise reduction
    │
    ▼
[2] Canny Edge Detection            ← find edges in the scene
    │
    ▼
[3] Contour Detection               ← find the largest 4-sided shape
    │
    ▼
[4] Perspective Transform           ← warp to bird's-eye flat view
    │
    ▼
[5] Adaptive Thresholding           ← clean high-contrast output
    │
    ▼
Scanned Output
```

### CV Concepts Applied

| Concept | Where Used |
|---|---|
| Grayscale conversion | Preprocessing |
| Gaussian Blur | Noise reduction before edge detection |
| Canny Edge Detection | Finding document boundary |
| Contour Detection | Isolating the document shape |
| Polygon Approximation (`approxPolyDP`) | Reducing contour to 4 corners |
| Homography / Perspective Transform | Correcting skew and angle |
| Adaptive Thresholding | Post-processing for clean scan look |

---

## 🗂️ Project Structure

```
smart-doc-scanner/
├── scanner.py          # Main pipeline script
├── requirements.txt    # Python dependencies
├── README.md
├── samples/            # Put your test images here
└── output/             # Scanned results are saved here (auto-created)
```

---

## ⚙️ Setup

### Prerequisites
- Python 3.8+
- pip

### Install dependencies

```bash
git clone https://github.com/<your-username>/smart-doc-scanner.git
cd smart-doc-scanner
pip install -r requirements.txt
```

---

## 🚀 Usage

### Scan a single image

```bash
python scanner.py --image samples/my_document.jpg
```

Output is saved to `output/my_document_scanned.png`

### Debug mode — see each processing step

```bash
python scanner.py --image samples/my_document.jpg --debug
```

This opens windows showing:
1. Original resized image
2. Canny edge map
3. Detected document contour
4. Perspective-corrected image
5. Final scanned output

Press any key to step through each stage.

### Batch mode — scan all images in a folder

```bash
python scanner.py --batch samples/
```

### Custom output directory

```bash
python scanner.py --image doc.jpg --output my_results/
```

---

## 📌 Tips for Best Results

- Ensure the document is placed on a **contrasting background** (dark table / light paper works best)
- Adequate lighting helps edge detection work cleanly
- The document should occupy a significant portion of the frame
- If auto-detection fails, a fallback returns the full image with perspective correction

---

## 🔧 Known Limitations

- Works best with flat, rectangular documents
- Very low-contrast backgrounds (white paper on white table) may confuse edge detection
- Does not currently support real-time webcam scanning (can be extended)

---

## 🛠️ Possible Extensions

- Real-time webcam-based scanning
- Multi-page PDF export
- OCR integration (Tesseract) for text extraction
- Mobile deployment via Flask API

---

## 📚 References

- OpenCV Documentation: https://docs.opencv.org
- Canny Edge Detection: J. Canny, "A Computational Approach to Edge Detection", IEEE TPAMI, 1986
- Perspective Transform: Hartley & Zisserman, "Multiple View Geometry in Computer Vision"

---

## 👤 Author

Ishaan — VIT Bhopal | Computer Vision (CSE3010)
