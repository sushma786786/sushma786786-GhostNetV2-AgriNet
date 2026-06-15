# Algorithms

## Algorithm 1: Data Preprocessing and Augmentation

Input: Raw leaf image dataset `D = {I1, I2, ..., In}`  
Output: Preprocessed and augmented dataset `D'`

1. Resize each image to `224 × 224`.
2. Normalize using `(I - μ) / σ`.
3. Apply augmentation:
   - Rotation
   - Horizontal and vertical flipping
   - Scaling with factor `α ∈ [0.8, 1.2]`

## Algorithm 2: Feature Extraction

1. Apply GhostNetV2-inspired convolution blocks.
2. Generate intrinsic and cheap feature maps.
3. Apply attention refinement.
4. Fuse multi-scale features.

## Algorithm 3: Classification

1. Flatten fused feature map.
2. Pass through fully connected layers.
3. Apply Softmax.
4. Return predicted class.

## Algorithm 4: Evaluation

Compute accuracy, precision, recall, and F1-score.
