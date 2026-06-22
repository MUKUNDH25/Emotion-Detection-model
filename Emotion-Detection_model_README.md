# Speech Emotion Recognition Pipeline

An end-to-end pipeline that takes an **audio clip**, transcribes the speech to text, and predicts the **emotions** expressed in it. Built with OpenAI Whisper for transcription and a TF-IDF + neural network classifier for multi-label emotion detection.

**Audio → Transcribed Text → Predicted Emotions**

---

## Overview

The system works in three stages:

1. **Speech-to-Text** — An audio file is converted to 16 kHz mono WAV and transcribed using OpenAI Whisper.
2. **Emotion Classification** — The transcribed text is vectorized with TF-IDF and passed to a neural network that predicts which of 6 emotions are present.
3. **End-to-End Inference** — Given any audio file, the pipeline returns a list of detected emotions in a single call.

The classifier is **multi-label**: a single passage can be tagged with more than one emotion at the same time (e.g. both `anger` and `sadness`).

---

## Emotions Detected

`joy` · `sadness` · `anger` · `fear` · `love` · `surprise`

---

## Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌──────────────┐    ┌───────────────────┐
│  Audio file │ →  │  Whisper (ASR)   │ →  │   TF-IDF     │ →  │  Neural Network   │
│ (.opus/.wav)│    │  speech → text   │    │ vectorizer   │    │  (multi-label)    │
└─────────────┘    └──────────────────┘    └──────────────┘    └─────────┬─────────┘
                                                                          ↓
                                                              ['joy', 'love', ...]
```

---

## Dataset

A 6-emotion text dataset, with each line formatted as `text;label`.

| Split      | Sentences | Paragraphs |
|------------|-----------|------------|
| Train      | 16,000    | 5,333      |
| Validation | 2,000     | 666        |
| Test       | 2,000     | 666        |

**Multi-label construction:** Sentences are grouped into "paragraphs" of 3, and the union of their emotion labels becomes the target. This converts the original single-label dataset into a multi-label problem, so the model learns to recognize multiple co-occurring emotions in a passage.

---

## Model

A feed-forward neural network built in Keras:

```
Input (TF-IDF, 2000 features)
   → Dense(128, ReLU) → Dropout(0.5)
   → Dense(64,  ReLU) → Dropout(0.5)
   → Dense(6, Sigmoid)
```

| Component        | Choice                                  |
|------------------|-----------------------------------------|
| Features         | TF-IDF (2,000 features, 1–2 grams)      |
| Output activation| Sigmoid (one independent prob per label)|
| Loss             | Binary cross-entropy                    |
| Optimizer        | Adam (lr = 0.001)                       |
| Regularization   | Dropout (0.5) + EarlyStopping           |
| Decision threshold| 0.4                                    |

---

## Results

Evaluated on the held-out test set (multi-label metrics):

| Metric            | Score |
|-------------------|-------|
| **Micro-avg F1**  | 0.85  |
| **Hamming Loss**  | 0.12  |
| Macro-avg F1      | 0.79  |

**Per-emotion F1:**

| Emotion  | Precision | Recall | F1   | Support |
|----------|-----------|--------|------|---------|
| joy      | 0.90      | 0.94   | 0.92 | 488     |
| sadness  | 0.86      | 0.90   | 0.88 | 427     |
| anger    | 0.85      | 0.76   | 0.80 | 245     |
| fear     | 0.80      | 0.82   | 0.81 | 198     |
| love     | 0.72      | 0.70   | 0.71 | 142     |
| surprise | 0.69      | 0.52   | 0.59 | 63      |

> **Note:** `joy` and `sadness` perform best (large support); `surprise` and `love` are harder due to fewer training examples. Per-emotion confusion matrices are generated in the notebook.

---

## Tech Stack

- **Python**
- **OpenAI Whisper** — automatic speech recognition
- **ffmpeg** — audio format conversion
- **scikit-learn** — TF-IDF vectorization, MultiLabelBinarizer, evaluation metrics
- **TensorFlow / Keras** — neural network
- **matplotlib** — confusion matrix plots

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
sudo apt-get install -y ffmpeg
```

### 2. Prepare the dataset

Place the dataset files where the notebook expects them and update the paths at the top:

```
train dataset for NN model.txt
validation dataset for NN model.txt
test dataset for NN model.txt
```

### 3. Run the notebook

Open `Emotional-Detection_model.ipynb` and run the cells in order to:
- load and preprocess the data
- train the model
- evaluate on the test set
- run end-to-end audio → emotion inference

### 4. Predict on your own audio

```python
audio_path = "path/to/your_audio.wav"

text = speech_to_text(audio_path)        # Whisper transcription
emotions = predict_only(text)            # multi-label emotion prediction

print("Transcribed text:", text)
print("Predicted emotions:", emotions)
```

---

## Project Structure

```
.
├── Emotional-Detection_model.ipynb   # Main notebook (full pipeline)
├── requirements.txt           # Python dependencies
├── README.md
└── data/                      # Dataset files (not committed)
```

---

## Possible Improvements

- Replace TF-IDF with contextual embeddings (e.g. a transformer/BERT encoder) for better semantic understanding.
- Address class imbalance for `surprise` and `love` (class weights or resampling).
- Tune the decision threshold per emotion instead of a single global 0.4.
- Add a simple web UI (Streamlit / Gradio) for live audio upload and prediction.

---

## License

MIT — feel free to use and adapt.
