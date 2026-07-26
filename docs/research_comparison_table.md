# Research Papers Comparison Table

## Methodology, Research Gaps, Datasets & Future Scope Analysis

| **Paper** | **Methodology** | **Research Gaps** | **Dataset Used** | **Future Scope** |
|-----------|----------------|-------------------|------------------|------------------|
| **1. YOLOv8 Wildlife Classification (2024)** | • YOLOv8 architecture with transfer learning<br>• Global Attention Mechanism (GAM) module<br>• Multi-scale feature fusion<br>• WIoUv3 bounding box regression<br>• Adaptive preprocessing<br>• Data augmentation | • Generalization across diverse geographical environments<br>• Handling severely occluded animals<br>• Real-time processing for edge devices<br>• Limited data for rare/endangered species | • Custom camera trap dataset (9,000+ images)<br>• Species: Tigers, Deer, Elephants<br>• Multiple environmental conditions<br>• Various camera angles | • IoT integration for real-time alerts<br>• Rare species detection expansion<br>• Edge computing deployment<br>• Multi-modal data fusion (thermal + RGB) |
| **2. MegaDetector Framework (2023-2024)** | • YOLOv5-based object detector<br>• Two-stage framework (detection → classification)<br>• Transfer learning from aggregated datasets<br>• Three-class detection (animal/human/vehicle)<br>• Blank image filtering | • Manual annotation for rare species<br>• Difficulty with small animals (insects, rodents)<br>• Cross-dataset performance variability<br>• Need for automated confidence threshold tuning | • LILA BC: 1M+ images<br>• Snapshot Serengeti: 225K images<br>• WCS Camera Traps: North American wildlife<br>• 100+ global camera trap projects | • Automated species identification<br>• Active learning for continuous improvement<br>• Wildlife Insights platform integration<br>• Cloud-based citizen science processing |
| **3. Snapshot Serengeti Deep CNN (2023)** | • Deep Convolutional Neural Networks<br>• Architectures: ResNet-50, DenseNet-121, Vision Transformers<br>• Transfer learning from ImageNet<br>• Fine-tuning on domain data<br>• Data augmentation (rotation, flipping, color jittering)<br>• Deep active learning | • Confusion between visually similar species<br>• Nighttime/low-quality image performance<br>• Imbalanced dataset (rare species <100 samples)<br>• Lack of behavioral context | • Snapshot Serengeti dataset<br>• 225,000+ camera trap images<br>• 48 African animal species<br>• Serengeti National Park, Tanzania<br>• Citizen science labeled | • Behavioral classification (feeding, mating, hunting)<br>• Temporal analysis (migration, seasonal changes)<br>• Ecological population models<br>• Cross-regional transfer (African → Asian) |
| **4. DeepSORT Wildlife Tracking (2023-2024)** | • DeepSORT algorithm (SORT + deep features)<br>• YOLOv8 for detection<br>• CNN for appearance embeddings (128-D)<br>• Hungarian algorithm + Kalman filter<br>• Siamese network for re-identification<br>• Tracking metrics: MOTA, MOTP, ID switches | • Tracking fast-moving animals (cheetahs, birds)<br>• Performance in crowded scenes (herds)<br>• Need for species-specific tracking models<br>• Long-term multi-camera tracking | • Custom annotated video sequences<br>• Track ID annotations<br>• Species: Butterflies, squirrels, deer, elephants<br>• Challenging scenarios: occlusions, lighting changes | • 3D trajectory reconstruction (multi-camera)<br>• Behavior prediction from movement<br>• GPS collar data integration<br>• Long-term individual tracking (weeks/months) |
| **5. Training Data Quality Impact (2023)** | • Systematic label noise injection (0-20%)<br>• Dataset size reduction experiments (25-100%)<br>• Architecture comparison (ResNet, EfficientNet, YOLOv8)<br>• Ecological metric evaluation<br>• Robustness testing | • Automated quality assessment methods<br>• Uncertainty quantification in predictions<br>• Best practices for data collection<br>• Impact of temporal data gaps | • Multiple camera trap datasets<br>• Synthetic noise injection for controlled experiments<br>• Real-world noisy datasets for validation | • Automated data cleaning pipelines<br>• Active learning for efficient labeling<br>• Confidence-based filtering for ecology<br>• Minimum dataset requirement guidelines |

---

## Key Performance Metrics Comparison

| **Paper** | **Accuracy/Performance** | **Key Metric** | **Evaluation Method** |
|-----------|-------------------------|----------------|----------------------|
| **YOLOv8 Classification** | 97.39% training accuracy | 96.50% validation F1-score | Cross-validation on custom dataset |
| **MegaDetector** | Filters 70% blank images | High precision in filtering | Global multi-dataset validation |
| **Snapshot Serengeti CNN** | 93.8% accuracy | 48-species classification | Holdout test set evaluation |
| **DeepSORT Tracking** | 30+ FPS real-time | 60% reduction in ID switches vs SORT | MOTA/MOTP benchmarking |
| **Data Quality Study** | Tolerates 10% noise | Robust to 50% data reduction | Controlled experiments |

---

## Datasets Used Across All Papers

| **Dataset Name** | **Size** | **Species** | **Region** | **Papers Using** |
|------------------|----------|-------------|-----------|------------------|
| **Snapshot Serengeti** | 225,000+ images | 48 species | Tanzania | Paper 2, 3 |
| **LILA BC** | 1,000,000+ images | 1,000+ species | Global | Paper 2 |
| **WCS Camera Traps** | 500,000+ images | 100+ species | North America | Paper 2 |
| **Custom Collections** | 9,000-50,000 images | Varies | Varies | Paper 1, 4, 5 |
| **iNaturalist** | 675,000+ images | 5,000+ species | Global | Background references |

---

## Common Research Gaps Identified

1. **Generalization Challenge** - Models struggle when deployed in environments different from training data
2. **Rare Species Problem** - Long-tail distribution (few samples for endangered species)
3. **Edge Computing Gap** - Research models too complex for battery-powered camera traps
4. **Behavioral Understanding** - Focus on "what" (species ID) not "why" (behavior analysis)
5. **Data Quality** - Need for better automated quality assessment and cleaning

---

## Future Research Directions (Consensus)

1. **Edge AI Deployment** - On-device model optimization for remote cameras
2. **Few-Shot Learning** - Rapid adaptation to new species with minimal training data
3. **Multi-Modal Fusion** - Combining visual, acoustic, thermal, and GPS information
4. **Active Learning** - Reducing manual annotation burden through smart sampling
5. **Explainable AI** - Understanding what features models use for decisions
6. **Climate Integration** - Linking species distribution to environmental changes

---

## Technologies & Algorithms Summary

### Detection Algorithms:
- **YOLO** (v5, v8) - Real-time object detection
- **Faster R-CNN** - High accuracy, slower inference
- **MegaDetector** - Specialized for camera trap filtering

### Classification Architectures:
- **ResNet-50** - Residual learning, 50 layers
- **DenseNet-121** - Dense connections, parameter efficient
- **Vision Transformers (ViT)** - Attention-based, state-of-the-art
- **EfficientNet** - Compound scaling, efficient

### Tracking Algorithms:
- **DeepSORT** - Deep association metrics
- **SORT** - Simple online real-time tracking (baseline)
- **Kalman Filter** - Motion prediction
- **Hungarian Algorithm** - Data association

### Training Techniques:
- **Transfer Learning** - Pre-training on ImageNet/COCO
- **Data Augmentation** - Rotation, flipping, color jittering
- **Active Learning** - Smart sample selection
- **Multi-Task Learning** - Joint detection + classification

---

**Prepared for:** Literature Review Presentation  
**Course Project:** Vision-Based Wildlife Monitoring System
