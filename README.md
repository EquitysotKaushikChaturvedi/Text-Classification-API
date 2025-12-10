# Text Classification API

A FastAPI-based REST API for text classification using fine-tuned DistilBERT model. This project demonstrates how to train, deploy, and serve a custom NLP model with a web frontend.

---

## Project Overview

This project consists of three main components:

1. **Model Training** (`train.py`) - Fine-tune DistilBERT on custom dataset
2. **FastAPI Backend** (`app.py`) - REST API server with CORS enabled
3. **HTML Frontend** (`index.html`) - Web interface to interact with the API

### What Does This Project Do?

- **Train**: Fine-tunes a DistilBERT model on custom text classification data
- **Predict**: Classifies new text using the trained model via API
- **Serve**: Provides HTTP endpoints for predictions with web interface support

---

## Project Structure

```
.
├── app.py                      # FastAPI application with CORS middleware
├── app_classifier.py           # Alternative classifier implementation
├── train.py                    # Model training script
├── index.html                  # Web frontend (HTML/JavaScript)
├── config.json                 # Model configuration
├── requirements.txt            # Python dependencies
├── train.csv                   # Training dataset
├── valid.csv                   # Validation dataset
├── tokenizer_config.json       # Tokenizer configuration
├── spiece.model                # Sentencepiece tokenizer model
└── README.md                   # This file
```

---

##  What Each File Does

### **app.py** (FastAPI Backend)
- **Purpose**: REST API server that handles prediction requests
- **Key Features**:
  - CORS middleware enabled for frontend requests
  - Model loading from local directory
  - Two prediction endpoints: `/predict` and `/predict_text`
  - Health check endpoint: `/health`
- **Endpoints**:
  ```
  GET  /              → API information
  GET  /health        → Check if model is loaded
  POST /predict       → Classify single or multiple texts
  POST /predict_text  → Classify text (used by frontend)
  ```

### **train.py** (Model Training)
- **Purpose**: Fine-tunes DistilBERT on your custom dataset
- **Key Features**:
  - Loads training and validation data from CSV files
  - Fine-tunes the model with specified hyperparameters
  - Saves trained model to local directory
  - Generates `id2label.json` for label mapping
- **How it works**:
  1. Loads data from `train.csv` and `valid.csv`
  2. Tokenizes text using DistilBERT tokenizer
  3. Fine-tunes model on training data
  4. Evaluates on validation data
  5. Saves model weights and configuration

### **index.html** (Web Frontend)
- **Purpose**: User-friendly web interface for text classification
- **Features**:
  - Text input field for user to enter text
  - Submit button to send request to API
  - Display prediction results (label and confidence score)
  - Error handling for network issues
- **How it works**:
  1. User enters text in the input field
  2. JavaScript sends POST request to `http://127.0.0.1:8000/predict_text`
  3. API returns predictions
  4. Results displayed on the page

### **train.csv & valid.csv** (Datasets)
- **Purpose**: Training and validation data for model fine-tuning
- **Format**: Expected CSV with columns:
  - `text` - The input text to classify
  - `label` - The class label (e.g., "positive", "negative")

### **config.json** (Model Configuration)
- **Purpose**: Stores model architecture and settings
- **Contains**:
  - Model type (e.g., "distilbert")
  - Vocabulary size
  - Hidden dimensions
  - Number of attention heads
  - etc.

### **tokenizer_config.json & spiece.model** (Tokenizer)
- **Purpose**: Tokenizer configuration and vocabulary for converting text to tokens
- **Used by**: Both training and inference to preprocess text

---

## Installation & Setup

### 1. **Install Dependencies**
```powershell
pip install -r requirements.txt
```

**Dependencies Explained**:
- `transformers` - Access to pre-trained models like DistilBERT
- `datasets` - Easy data loading and processing
- `torch` - Deep learning framework (backbone of transformers)
- `fastapi` - Web framework for building REST APIs
- `uvicorn` - Server to run the FastAPI app
- `pydantic` - Data validation for API requests/responses

### 2. **Prepare Your Model**
The model should be located at: `C:\Users\Delll\Downloads\my_local_model`

**Model directory should contain**:
```
my_local_model/
├── pytorch_model.bin      # Model weights
├── config.json            # Model config
├── tokenizer_config.json  # Tokenizer config
├── spiece.model           # Tokenizer vocabulary
└── id2label.json          # Label mapping (optional)
```

---

## How to Train the Model

```powershell
python train.py
```

**What this does**:
1. Loads `train.csv` and `valid.csv`
2. Fine-tunes DistilBERT for text classification
3. Saves the model to `my_local_model` directory
4. Creates `id2label.json` for label name mapping

**Training files**:
- `train.csv` - Used to train the model
- `valid.csv` - Used to validate during training

---

## How to Run the API Server

```powershell
$env:MODEL_DIR="C:\Users\Delll\Downloads\my_local_model"
$env:DEVICE="cpu"   # Use "cuda" if GPU available
uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

**Server Info**:
- **API URL**: `http://127.0.0.1:8000`
- **Auto-docs**: `http://127.0.0.1:8000/docs` (Swagger UI)
- **Alternative docs**: `http://127.0.0.1:8000/redoc` (ReDoc)

---

## How to Run the Frontend

**Option 1: Using Python HTTP Server**
```powershell
# From the project directory
python -m http.server 5500
```

**Option 2: Using Live Server (VS Code)**
- Install "Live Server" extension
- Right-click `index.html` → "Open with Live Server"

**Then access**: `http://127.0.0.1:5500`

---

## CORS Configuration

**Why CORS is needed**:
- Frontend runs on port 5500
- Backend runs on port 8000
- Browsers block cross-origin requests by default

**Solution in app.py**:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

This allows the frontend to send requests to the API without browser blocking.

---

## Testing the API

### Method 1: Using Python
```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/predict_text",
    json={"text": "This is a great product!"}
)
print(response.json())
```

### Method 2: Using PowerShell
```powershell
$body = @{text = "This is a great product!"} | ConvertTo-Json
Invoke-WebRequest -Uri "http://127.0.0.1:8000/predict_text" `
    -Method POST `
    -ContentType "application/json" `
    -Body $body | Select-Object -ExpandProperty Content
```

### Method 3: Using Swagger UI
1. Go to `http://127.0.0.1:8000/docs`
2. Click on POST `/predict_text`
3. Click "Try it out"
4. Enter your text in the request body
5. Click "Execute"

### Expected Response
```json
{
  "predictions": [
    [
      {"label": "positive", "score": 0.98}
    ]
  ]
}
```

---

## API Response Format

### Successful Response (200)
```json
{
  "predictions": [
    [
      {
        "label": "positive",
        "score": 0.9823
      }
    ]
  ]
}
```

### Error Response (500)
```json
{
  "detail": "Model not loaded: [error details]"
}
```

---

## Complete Workflow

### Step 1: Train the Model
```powershell
python train.py
```
- Creates trained model in `my_local_model` directory
- Generates `id2label.json` with label mappings

### Step 2: Start the Backend
```powershell
$env:MODEL_DIR="C:\Users\Delll\Downloads\my_local_model"
$env:DEVICE="cpu"
uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```
- Server runs on `http://127.0.0.1:8000`
- CORS enabled for frontend requests
- Model is automatically loaded on startup

### Step 3: Start the Frontend
```powershell
python -m http.server 5500
```
- Frontend accessible at `http://127.0.0.1:5500`

### Step 4: Use the Application
1. Open `http://127.0.0.1:5500` in browser
2. Enter text in the input field
3. Click submit
4. View predictions on the page

---

## Troubleshooting

### "Failed to fetch" Error
**Problem**: Frontend cannot reach backend
**Solution**: Ensure CORS is enabled in `app.py` and backend is running on port 8000

### "Model not loaded" Error
**Problem**: Model directory not found
**Solution**: 
1. Check `MODEL_DIR` environment variable points to correct path
2. Ensure model files exist in that directory
3. Verify you have trained the model using `train.py`

### "Address already in use"
**Problem**: Port 8000 or 5500 is already taken
**Solution**:
```powershell
# Stop all Python processes
Stop-Process -Name python -Force

# Or use different ports
uvicorn app:app --host 127.0.0.1 --port 8001
python -m http.server 5501
```

---

## Environment Variables

| Variable | Value | Purpose |
|----------|-------|---------|
| `MODEL_DIR` | `C:\Users\Delll\Downloads\my_local_model` | Location of trained model |
| `DEVICE` | `cpu` or `cuda` | Use CPU or GPU for inference |

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Model** | DistilBERT | Fast, lightweight transformer model |
| **Framework** | FastAPI | Modern Python web framework |
| **Server** | Uvicorn | ASGI server for async Python apps |
| **Frontend** | HTML/JavaScript | User interface |
| **ML Library** | Hugging Face Transformers | Access to pre-trained NLP models |
| **Deep Learning** | PyTorch | Tensor computation and neural networks |

---

## Key Concepts Explained

### **DistilBERT**
- Smaller, faster version of BERT
- 40% smaller, 60% faster, keeps 97% of knowledge
- Perfect for text classification tasks

### **Fine-tuning**
- Taking a pre-trained model and adapting it to your specific task
- Requires much less data than training from scratch
- Faster training time

### **REST API**
- Web service that uses HTTP requests (GET, POST, etc.)
- `/predict_text` is an endpoint that accepts POST requests
- Returns JSON responses

### **CORS (Cross-Origin Resource Sharing)**
- Security feature that controls which origins can access your API
- Without it, browser blocks requests from different domains/ports
- `app.py` enables CORS to allow frontend requests

### **Tokenization**
- Converting text to numbers that the model understands
- DistilBERT uses WordPiece tokenization
- `spiece.model` contains the vocabulary

---

## Expected Results

For a well-trained model on sentiment analysis:

| Input | Predicted Label | Confidence |
|-------|-----------------|------------|
| "Great movie!" | positive | 0.98 |
| "Terrible experience" | negative | 0.95 |
| "It was okay" | neutral | 0.87 |

---

## License

This project is for educational and research purposes.

---

## Summary

**What the human does**:
1. Prepares training data (`train.csv`, `valid.csv`)
2. Runs training script to fine-tune the model
3. Starts the FastAPI server
4. Starts the HTML frontend server
5. Uses the web interface to classify text

**What the system does**:
1. Tokenizes input text
2. Passes tokens through DistilBERT model
3. Returns predictions with confidence scores
4. Handles HTTP requests and responses
5. Enforces CORS security

---

For questions or issues, check the troubleshooting section or review the code comments in `app.py` and `train.py`.
