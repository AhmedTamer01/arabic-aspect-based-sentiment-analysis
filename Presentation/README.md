# Arabic ABSA — Aspect-Based Sentiment Analysis

## Task
Multi-label aspect detection + per-aspect sentiment classification on Arabic restaurant/business reviews.

**Aspects:** food, service, price, cleanliness, delivery, ambiance, app_experience, general, none  
**Sentiments:** positive, negative, neutral  
**Model:** aubmindlab/bert-base-arabertv02 (two separate classifiers)  
**Final F1:** 76.8% | Precision: 76.7% | Recall: 77.0%

---

## Project Structure

```
submission/
├── MainNb.ipynb          # Full training + inference notebook
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── saved_models/
│   ├── aspect_model.pt           # Aspect detection model weights
│   ├── aspect_model_finetuned.pt # Fine-tuned aspect model weights
│   ├── sentiment_model.pt        # Sentiment classification model weights
│   └── sent_model_rated.pt       # Sentiment model with star rating tokens
└── aspect_thresholds.json        # Per-aspect optimal thresholds
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Data paths
Update these paths in the config cell of `MainNb.ipynb` to point to your local data:
```python
TRAIN_PATH     = "path/to/train_processed.csv"
VAL_PATH       = "path/to/val_processed.csv"
UNLABELED_PATH = "path/to/unlabeled_processed.csv"
```
The hidden test file is loaded separately:
```python
test_df = pd.read_excel("path/to/DeepX_hidden_test.xlsx")
```

### 3. Model weights
Model weights are in `saved_models/`. They are loaded automatically by the notebook.  
**Do not move or rename the `saved_models/` folder.**

---

## How to Reproduce Predictions

Open `MainNb.ipynb` and run cells in order. To skip retraining and go straight to inference:

1. Run all config/setup cells (imports, constants, class definitions)
2. Skip training cells — models load from `saved_models/`
3. Run the threshold loading cell:
   ```python
   with open("aspect_thresholds.json", "r") as f:
       ASPECT_THRESHOLDS = json.load(f)
   ```
4. Run the inference + submission cells at the bottom

---

## Architecture

### Aspect Detection Model
- Base: `aubmindlab/bert-base-arabertv02`
- Head: Linear(768 → 9) with sigmoid activation
- Loss: BCEWithLogitsLoss with per-class pos_weight for class imbalance
- Threshold: per-aspect tuned on validation set (saved in `aspect_thresholds.json`)
- Inference: category-aware masking (impossible aspects zeroed per business type)

### Sentiment Classification Model
- Base: `aubmindlab/bert-base-arabertv02`
- Head: Linear(768 → 3) with softmax
- Input format: `[RATING_{stars}] {review_text} [SEP] {aspect}`
- Loss: CrossEntropyLoss with class weights
- Inference: star rating prior override when model confidence < 0.45

### Key Improvements Applied
- Per-aspect threshold tuning on validation set
- Business category masking (hospitals can't have food/delivery aspects, etc.)
- Star rating token prepended to sentiment model input
- Star rating used as sentiment prior for uncertain predictions (confidence < 0.45)

---

## Training Config
```
MODEL_NAME     = aubmindlab/bert-base-arabertv02
MAX_LEN        = 192
BATCH_SIZE     = 16
EPOCHS_ASPECT  = 10  (early stopping patience=3)
EPOCHS_SENT    = 10  (early stopping patience=3)
LR             = 2e-5
GRAD_ACCUM     = 2
Hardware       = NVIDIA RTX 4060 6GB
```
