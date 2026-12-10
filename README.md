\# InspectIQ AI Pro



\### Intelligent Industrial Defect Detection \& Quality Inspection



!\[Status](https://img.shields.io/badge/Status-In%20Development-orange)

!\[Python](https://img.shields.io/badge/Python-3.12-blue)

!\[PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)

!\[YOLO](https://img.shields.io/badge/YOLO11-Computer%20Vision-green)

!\[CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900)



\## Project Overview



InspectIQ AI Pro is an industrial AI quality inspection

platform under active development.



The project aims to combine deep learning, computer

vision, anomaly detection and real-time analytics

to identify manufacturing defects and support

automated quality inspection.



\## Problem Statement



Traditional manual quality inspection can be

time-consuming, inconsistent and difficult to scale.



InspectIQ AI Pro aims to address these challenges

through intelligent visual inspection and automated

defect analysis.



\## Current Development Status



\### Completed



\- CUDA-enabled PyTorch environment

\- GPU compatibility testing

\- Industrial dataset preparation

\- Dataset validation and analysis

\- Duplicate image detection

\- Bounding box annotation validation

\- YOLO dataset conversion

\- Stratified dataset splitting

\- Training configuration

\- Baseline GPU inference benchmarking



\### Planned Features



\- Custom YOLO11 defect detection

\- PatchCore anomaly detection

\- Defect localization and heatmaps

\- Category-aware hybrid inspection engine

\- PASS, FAIL and REVIEW classification

\- Real-time camera inspection

\- Image and video inspection

\- Interactive analytics dashboard

\- PDF and CSV inspection reports

\- React frontend

\- FastAPI backend

\- SQLite database

\- Model optimization and deployment



\## Dataset Engineering



\### NEU Surface Defect Dataset



The prepared dataset contains six defect categories:



1\. Crazing

2\. Inclusion

3\. Patches

4\. Pitted Surface

5\. Rolled-in Scale

6\. Scratches



| Metric | Value |

|---|---:|

| Original images | 1,800 |

| Prepared images | 1,798 |

| Defect annotations | 4,183 |

| Training images | 1,258 |

| Validation images | 180 |

| Testing images | 360 |

| Defect categories | 6 |



Missing annotations and exact duplicate images

were excluded during dataset preparation.



No exact image duplicates were found across

the prepared dataset splits.



\### MVTec Anomaly Detection Dataset



| Metric | Value |

|---|---:|

| Total images analyzed | 5,354 |

| Industrial categories | 15 |

| Valid defect masks | 1,258 |



Initial anomaly detection categories:



\- Bottle

\- Grid

\- Metal Nut



\## GPU Benchmark



Initial pretrained YOLO11n inference benchmark:



| Metric | Result |

|---|---:|

| GPU | NVIDIA GTX 1650 Ti |

| GPU memory | 4 GB |

| Input resolution | 320 x 320 |

| Precision | FP32 |

| Average latency | 35.28 ms |

| P95 latency | 97.98 ms |

| Estimated throughput | 28.35 FPS |

| Peak allocated VRAM | 58.13 MB |

| Benchmark status | Passed |



This preliminary benchmark uses synthetic input

and five timed inference iterations.



It does not represent trained defect detection

accuracy, total GPU memory consumption or actual

live-camera performance.



\## Technology Stack



\### Current Technologies



\- Python

\- PyTorch

\- Ultralytics YOLO11

\- OpenCV

\- NumPy

\- Pandas

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- NVIDIA CUDA



\### Planned Technologies



\- PatchCore

\- FastAPI

\- ReactJS

\- Tailwind CSS

\- SQLite

\- Recharts

\- ONNX

\- ReportLab



\## Proposed System Architecture



```mermaid

flowchart TD

&#x20;   A\[Image Video Camera] --> B\[Image Preprocessing]

&#x20;   B --> C\[Product Category Routing]

&#x20;   C --> D\[YOLO Defect Detection]

&#x20;   C --> E\[PatchCore Anomaly Detection]

&#x20;   D --> F\[Quality Decision Engine]

&#x20;   E --> F

&#x20;   F --> G\[PASS FAIL REVIEW]

&#x20;   F --> H\[Defect Visualization]

&#x20;   G --> I\[FastAPI Backend]

&#x20;   H --> I

&#x20;   I --> J\[React Dashboard]

&#x20;   I --> K\[Inspection Database]

&#x20;   K --> L\[Analytics and Reports]

