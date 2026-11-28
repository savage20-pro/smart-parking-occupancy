# Smart Parking Occupancy Detection

Deep Learning project, Vizja University (2026/27) — **Emir Anış**
Based on leadingindia.ai Teaching Project **#84 "Smart Parking Occupancy Detection"**.

**Live app:** https://smart-parking-emir.streamlit.app

## Problem and users

Drivers lose time driving around a full parking lot. A fixed camera already looks at many lots. This prototype checks every marked parking space in a camera frame and shows which spaces are free, so that:

- **drivers** can see before they arrive whether it is worth coming and which area has free spaces;
- **the operator** can switch the entrance sign to "FULL" and see spaces that need a manual check.

An LLM (Google Gemini) turns the numbers into a short message for drivers and the operator.

## How it works

1. The positions of the parking spaces are marked once for each camera (polygons).
2. Every new frame is cut into one image per space (96×96).
3. A CNN classifies each space as **empty** or **occupied**.
4. The app draws the result on the frame (green = free, red = occupied, yellow = unsure, probability between 0.35 and 0.65), counts free spaces by area (left / centre / right) and asks the LLM for advice.

![example](images/app_example.jpg)

## Data

[PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) (Federal University of Paraná) — frames from three parking lots (PUCPR, UFPR04, UFPR05) in sunny, cloudy and rainy weather, every space labelled. I used the copy on Hugging Face (`Voxel51/PKLot`) and took a subset of 405 frames.

To avoid leakage the split is **by day**: training, validation and test frames come from different days.

| Split | Frames | Space crops (empty / occupied) |
|---|---|---|
| Train | 270 | 7,977 / 7,143 |
| Validation | 60 | 1,716 / 1,420 |
| Test | 75 | 1,720 / 2,284 |

## Models and results (test set, 4,004 spaces)

| Model | Training | Accuracy | F1 empty | F1 occupied | Free-space count error per frame |
|---|---|---|---|---|---|
| YOLOv8n car detector (COCO) | none | 82.0% | – | recall 68.6% | 10.6 spaces |
| Baseline CNN (3 conv blocks) | 6 epochs | 97.2% | 0.968 | 0.975 | – |
| **MobileNetV2** (transfer learning, frozen base) | 6 epochs | **99.4%** | **0.993** | **0.995** | **0.26 spaces** |

- The pretrained YOLO detector misses many cars on the large PUCPR lot (72.5% accuracy there) because the cars far from the camera are small and partly hidden. Training on the space crops fixes this.
- MobileNetV2 got the exact free-space count in 55 of 68 test frames.
- Accuracy by weather: cloudy 99.9%, rainy 99.7%, sunny 99.0% (most errors are on sunny days, with strong shade).
- Accuracy by lot: PUCPR 99.6%, UFPR05 99.5%, UFPR04 98.6%.

| Baseline CNN | MobileNetV2 |
|---|---|
| ![cm baseline](images/cm_baseline_cnn.png) | ![cm mobilenet](images/cm_mobilenetv2.png) |

YOLOv8n without training (only detected cars are boxed):

![yolo](images/yolo_example.jpg)

## Error analysis

![failures](images/failures.png)

MobileNetV2 made 22 mistakes on 4,004 test spaces. Looking at them:
- **dark cars on dark asphalt or in shade** are missed (e.g. probability 0.06 for a black car);
- **neighbouring cars inside the crop**: the space is slanted but the crop is a rectangle, so part of the next car is visible;
- **trees and people** cover the space (UFPR04, a person loading a car);
- **some labels look wrong**: a white car clearly standing in a space labelled "empty" — here the model is right and the dataset label is wrong.

Possible fixes: cut the space with its real polygon (mask the neighbours), more sunny training frames with strong shadows, and fine-tuning the last MobileNetV2 layers.

## Repository

- `streamlit_app.py` — the web app
- `model/parking_model.onnx.part0-2` — MobileNetV2 exported to ONNX, split in 3 parts because of the GitHub upload limit (the app joins them; on Linux: `cat parking_model.onnx.part* > parking_model.onnx`)
- `layouts.json` — marked parking spaces for each camera
- `samples/` — test frames for the demo (with their PKLot labels)
- `notebook/Smart_Parking_Emir_Anis.ipynb` — data preparation, training, evaluation and YOLO baseline (Google Colab)
- `images/` — figures

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

For the LLM advice set a Gemini API key as `GEMINI_API_KEY` (environment variable or Streamlit secret).

## Limitations and responsible use

- Works only for cameras whose spaces are marked. If the camera moves, the spaces must be marked again — this happened in the UFPR04 data, and with the old marks the free count was wrong.
- No night or snow images in the data; the model was tested only on these three Brazilian lots.
- The camera sees cars, not people, but a real system should still blur number plates and faces and keep no video.
- Unsure spaces are shown in yellow and should be checked by a person. The app is a decision support tool, not a final authority.
