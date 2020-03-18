# You only look once (YOLO) 
It is object detection system targeted for real-time processing. The major concept of YOLO is to build a CNN network to predict a (S, S, B×5 + C) tensor. 
![YOLO makes SxS predictions with B boundary boxes.](https://miro.medium.com/max/4226/1*OuMJUWo2rXYA-GYU63NUGw.jpeg)

## Algorithm
_Input: image_

1. Divide the image into a grid of S x S cells
2. For each grid cell:
   * predict B boundary boxes and each box has one box confidence score (reflects how likely the box contains an object (objectness) and how accurate is the boundary box),
   * detect one object only regardless of the number of boxes B,
   * predict C conditional class probabilities (one per class for the likeliness of the object class).
![Steps of YOLO](https://miro.medium.com/max/3430/1*e0VY6U1_WMF2KBoKQNZvkQ.png)

## Detailed Description
### Grid Cell
  * Each grid cell only predicts one object and a fixed number of bounding boxes for the predicted object.
  * But is has C conditional class probabilities
     * The probability that detected object belongs to a particular class (one probability per category for each cell)
### Bounding Box
  * Each boundary box contains 5 elements: (x, y, w, h) and a box confidence score.
  * The confidence score reflects how likely the box contains an object and how accurate is the boundary box. 
  * We normalize the bounding box width w and height h by the image width and height. x and y are offsets to the corresponding cell. Hence, x, y, w and h are all between 0 and 1.

### Scores:
  * Box confidence score = P(object) * IoU
  * Conditional confidence score = P(class| object)
  * Class confidence score = P(class) * IoU = box confidence score * conditional class probablity (measures the classification and location of the object)
  * Where:
      * P(object) = the probability that the box contains an object.
      * IoU = (Intersection over union) between the bounding box and the ground truth.
      * p(class_i|object) = the probablity the object belongs to the class_i given an object is present
      * p(class_i) = the probability the object belongs to the class_i

### Network structure
* It uses a CNN network to reduce the spatial dimension to S×S with 1024 output channels at each location.
* Then it preforms linear regression using two fully connected layers to make S×S×B boundary box predictions.
* To make a final prediction, keep those with box confidence scores higher than some treshold as our final predictions.
* So, YOLO’s prediction has a shape of (S, S, B×5 + C)
#### Loss function
* Uses sum-squared error between the predictions and the ground truth to calculate loss.
* It is the sum of **classification loss**, **localisation loss**(errors between the predicted boundary box and the ground truth) and **confidence loss**
  * **classification loss**
![If an object is detected](https://miro.medium.com/max/2908/1*lF6SCAVj5jMwLxs39SCogw.png)
  * **localisation loss**
     * measures the errors in the predicted boundary box locations and sizes. 
     * We only count the box responsible for detecting the object.
![](https://miro.medium.com/max/3196/1*BwhGMvffFfqtND9413oiwA.png)
  * **confidence loss**
     * If object is detected in the box
![If object is detected in the box](https://miro.medium.com/max/3316/1*QT7mwEbyLJYIxTYtOWClFQ.png)
     * If object is not detected in the box
![If object is not detected in the box](https://miro.medium.com/max/3052/1*Yc_OJIXOoV2WaGQ6PqhTXA.png)

### Inference: Non-maximal suppression
* YOLO can make duplicate detections for the same object. To fix this, YOLO applies non-maximal suppression to remove duplications with lower confidence.
* One possible implementation:
   1. Sort the predictions by the confidence scores.
   2. Start from the top scores, ignore any current prediction if we find any previous predictions that have the same class and IoU > 0.5 with the current prediction.
   3. Repeat step 2 until all predictions are checked.

# YOLO v2
YOLOv2 is the second version of the YOLO with the objective of improving the accuracy significantly while making it faster.
## Accuracy improvement
### Batch normalization
### High resolution classifier
### Convolution with Anchor Boxes
### Dimension clusters
### Direction location prediction
### Fine-grained features
### Multi-scale Training
## Speed improvement
### Replace VGG16 (30.69 billion flops for a single pass over 224 × 224 image) for custom GoogLeNet (8.52 billion flops) at the expense of accuracy drop on the top5
### Further simplification by replacing the CNN backbone with DarkNet (5.58 billion flops)

# YOLO v3
It uses multi-label classification. YOLOv3 replaces the softmax function with independent logistic classifiers to calculate the likeliness of the input belongs to a specific label. Instead of using mean square error in calculating the classification loss, YOLOv3 uses binary cross-entropy loss for each label.
YOLOv3 predicts an objectness score for each bounding box using logistic regression.

YOLOv3 makes 3 predictions per location. Each prediction composes of a boundary box, a objectness and 80 class scores, i.e. N × N × [3 × (4 + 1 + 80) ] predictions.

### Sources:
* [Real-time Object Detection with YOLO, YOLOv2 and now YOLOv3](https://medium.com/@jonathan_hui/real-time-object-detection-with-yolo-yolov2-28b1b93e2088)