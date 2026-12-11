# SKILL-6: Dataset Audit and Visualisation

### Class Distribution, Image Quality and Annotation Validation

## Objective
To analyse and validate a computer vision dataset by examining class distribution, image quality, and annotation correctness before deep learning model training.

## Technologies Used
- Python
- Google Colab
- NumPy and Pandas
- Matplotlib and Seaborn
- OpenCV
- Pillow

## Dataset
**COCO128 Dataset**
- 80 object categories
- JPG/PNG images
- YOLO-format annotations

## Implementation
1. Dataset upload and extraction.
2. Image and annotation file identification.
3. Object class distribution analysis.
4. Class percentage calculation.
5. Image brightness and contrast analysis.
6. Blur and corrupted image detection.
7. YOLO annotation validation.
8. Missing and empty annotation detection.
9. Bounding-box coordinate validation.
10. Dataset audit report generation.

## Visualisations
- Class Distribution Bar Chart
- Class Percentage Pie Chart
- Image Quality Distribution
- Brightness and Contrast Histograms
- Blur Detection Graph
- Sample Image Visualisation
- Bounding-Box Width and Height Distribution

## Project Structure

```text
SKILL-6/
│
├── SKILL6_Dataset_Audit.ipynb
├── SKILL6_Dataset_Audit.py
├── README.md
│
└── skill6_audit_results/
    ├── class_distribution.csv
    ├── image_quality_report.csv
    ├── valid_annotations.csv
    ├── annotation_errors.csv
    └── dataset_audit_report.txt
```

## Execution
1. Open the notebook in Google Colab.
2. Run the installation and import cells.
3. Upload the COCO128 dataset ZIP.
4. Execute the remaining cells.
5. Observe the generated visualisations.
6. Review and download the audit reports.

## Outcome
Successfully analysed dataset class distribution, evaluated image quality, identified corrupted images, and validated YOLO annotations and bounding-box coordinates.

## Conclusion
Dataset auditing and visualisation help ensure data quality and annotation consistency, providing a reliable foundation for deep learning object detection.

---

**Skill:** 06  
**Domain:** Deep Learning and Computer Vision  
**Project:** VisionPort
