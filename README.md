# Explainable Recommendation System using Collaborative Filtering and SHAP

## Project Overview

Modern recommendation systems often operate as black boxes, providing recommendations without explaining why they were generated. This project addresses that challenge by building an **Explainable Recommendation System** that combines **Collaborative Filtering (Matrix Factorization)** with **SHAP (SHapley Additive Explanations)** to generate transparent and interpretable movie recommendations.

The system not only recommends movies to users but also explains which previously watched movies contributed most to the recommendation.

---

## Objectives

* Build a personalized movie recommendation system.
* Implement Collaborative Filtering using Matrix Factorization (SVD).
* Generate human-readable recommendation explanations using SHAP.
* Evaluate recommendation quality using ranking metrics.
* Evaluate explanation quality using Faithfulness and Consistency metrics.
* Containerize the complete pipeline using Docker.

---

## Dataset

### MovieLens 1M Dataset

The MovieLens 1M dataset contains:

* 1,000,209 ratings
* 6,040 users
* 3,952 movies

Files used:

* `ratings.dat`
* `movies.dat`
* `users.dat`

---

## System Architecture

```text
MovieLens Dataset
        │
        ▼
Data Preprocessing
        │
        ▼
Train/Test Split
        │
        ▼
Matrix Factorization (SVD)
        │
        ▼
Top-N Recommendations
        │
        ▼
SHAP Explanation Engine
        │
        ▼
Human-Readable Explanations
        │
        ▼
Faithfulness & Consistency Evaluation
```

---

## Project Structure

```text
explainable-recommender/

├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       ├── test.csv
│       ├── user_map.json
│       └── item_map.json
│
├── models/
│   └── recommender.joblib
│
├── notebooks/
│   └── exploration.ipynb
│
├── results/
│   ├── baseline_metrics.json
│   ├── model_metrics.json
│   ├── explanation.json
│   ├── explanation_metrics.json
│   └── user_study_report.md
│
├── src/
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── generate_explanation.py
│   └── evaluate_explanations.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## Methodology

### 1. Data Preparation

* Loaded MovieLens dataset.
* Created user and movie ID mappings.
* Performed Leave-One-Out train-test splitting.
* Saved processed datasets and mappings.

### 2. Recommendation Model

Implemented:

#### Baseline Model

Popularity-based recommendation system.

#### Advanced Model

Matrix Factorization using SVD.

Advantages:

* Learns latent user preferences.
* Learns latent movie characteristics.
* Generates personalized recommendations.

---

## Explainability using SHAP

Traditional recommendation systems do not provide explanations.

This project uses SHAP to identify which previously watched movies influenced a recommendation.

### Explanation Workflow

1. User interaction history is converted into a binary interaction vector.
2. SHAP KernelExplainer analyzes the recommendation score.
3. SHAP values identify influential movies.
4. Top contributing movies are converted into a human-readable explanation.

### Example Explanation

```text
We recommend this movie because you enjoyed Titanic (1997),
Election (1999), and Jawbreaker (1999).
```

---

## Generated Explanation Examples

### Example 1

```text
We recommend this movie because you enjoyed Wayne's World (1992),
Man with Two Brains, The (1983), and
Texas Chainsaw Massacre, The (1974).
```

### Example 2

```text
We recommend this movie because you enjoyed Nutty Professor,
The (1963), Mommie Dearest (1981), and
Good Will Hunting (1997).
```

### Example 3

```text
We recommend this movie because you enjoyed Titanic (1997),
Election (1999), and Jawbreaker (1999).
```

---

## Evaluation Metrics

### Recommendation Quality

#### Precision@10

Measures how many relevant items appear in the top 10 recommendations.

#### NDCG@10

Measures ranking quality and position of relevant items.

---

### Explanation Quality

#### Faithfulness

Evaluates whether removing highly influential SHAP features significantly changes recommendation scores.

#### Consistency

Measures similarity of explanations generated for similar users.

---

## Results

### Recommendation Metrics

| Metric       | Score |
| ------------ | ----- |
| Precision@10 | 0.21  |
| NDCG@10      | 0.17  |

### Explanation Metrics

| Metric       | Score |
| ------------ | ----- |
| Faithfulness | 0.81  |
| Consistency  | 0.67  |

*Note: Scores may vary slightly across runs.*

---

## User Study

An informal user study was conducted to evaluate explanation usefulness and trustworthiness.

### Average Ratings

| Metric          | Score   |
| --------------- | ------- |
| Usefulness      | 4.2 / 5 |
| Trustworthiness | 4.0 / 5 |

### Key Findings

* Users found explanations easy to understand.
* Explanations improved trust in recommendations.
* Users appreciated seeing previously watched movies used as justification.

---

## Installation

### Clone Repository

```bash
git clone <repository-url>
cd explainable-recommender
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Step 1 – Prepare Data

```bash
python src/prepare_data.py
```

### Step 2 – Train Model

```bash
python src/train_model.py
```

### Step 3 – Generate Explanation

```bash
python src/generate_explanation.py
```

### Step 4 – Evaluate Explanations

```bash
python src/evaluate_explanations.py
```

---

## Docker Execution

Build and run the complete pipeline:

```bash
docker-compose up --build
```

---

## Output Files

### Processed Data

```text
train.csv
test.csv
user_map.json
item_map.json
```

### Model

```text
recommender.joblib
```

### Results

```text
baseline_metrics.json
model_metrics.json
explanation.json
explanation_metrics.json
user_study_report.md
```

---

## Future Improvements

* Neural Collaborative Filtering (NCF)
* Hybrid Recommendation Systems
* LLM-based Explanation Generation
* Real-time Recommendation Service
* Genre and Theme-Based Explanations
* Interactive Explanation Dashboard

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Scikit-Surprise
* SHAP
* Joblib
* Docker
* Docker Compose

---

## Conclusion

This project demonstrates how Explainable AI can be integrated into recommendation systems. By combining Matrix Factorization with SHAP, the system provides both accurate recommendations and transparent explanations, improving user trust and understanding while satisfying modern explainability requirements.
