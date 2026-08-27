# 🎯 Tech Stack & Job Role Recommender System

A Flask-based Natural Language Processing (NLP) recommendation engine that matches candidate skill sets to tech industry job roles. Built for **DecodeLabs Project 3**, this system reads role configurations from an external dataset (`raw_skills.csv`), transforms text attributes into **TF-IDF feature vectors**, and calculates match percentages using **Cosine Similarity**.

---

## 📌 Features

- **External Dataset Ingestion**: Loads job role attributes dynamically from `raw_skills.csv`, decoupling data maintenance from application logic.
- **Content-Based Filtering**: Recommends target job roles based entirely on item properties without requiring historical user interaction logs.
- **TF-IDF Vectorization**: Transforms qualitative text into numerical feature arrays while penalizing high-frequency generic terms.
- **Cosine Similarity Engine**: Evaluates angular alignment between candidate profiles and job requirements, outputting percentage-based match scores[cite: 2].
- **Data Density Safeguard**: Enforces a minimum vector density threshold (at least 3 skills) to prevent vector sparsity issues[cite: 2].
- **Diagnostic API Outputs**: Returns interactive chart data, term weights, and vocabulary statistics via a JSON endpoint[cite: 2].

---

## 🛠️ Tech Stack & Dependencies

* **Language**: Python 3.8+
* **Web Framework**: Flask
* **Data Processing**: Pandas, NumPy
* **Machine Learning & NLP**: Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`)[cite: 2]

---

## 📂 Project Structure

```text
├── app.py                 # Core Flask application & recommendation pipeline
├── raw_skills.csv         # CSV dataset containing job roles and skill profiles
├── templates/
│   └── index.html         # Web user interface template
└── README.md              # Project documentation