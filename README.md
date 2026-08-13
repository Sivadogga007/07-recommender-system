# Recommendation System — Full Progression (Python)

A multi-stage recommendation platform built in **Python 3.10+** (NumPy, SciPy, Pandas, FastAPI) demonstrating the full industry progression: **Classical SVD Matrix Factorization**, **Neural Collaborative Filtering (NCF)**, **Two-Tower Retrieval + Deep Ranking**, and **GRU4Rec Sequential Personalization** evaluated under a leak-free temporal split protocol.

---

## Directory Structure

```
07-recommender-system/
├── README.md                   # Setup & execution guide
├── requirements.txt            # Python dependencies
├── src/                        # Core source code
│   ├── data_loader.py          # MovieLens data loader & temporal train/test splitter
│   ├── evaluation/
│   │   └── metrics.py          # Reusable evaluation harness (Recall@K, NDCG@K, RMSE)
│   ├── models/
│   │   ├── matrix_factorization.py # From-scratch SVD Matrix Factorization
│   │   └── ncf.py              # Neural Collaborative Filtering (NCF)
│   ├── retrieval/
│   │   └── two_tower.py        # Two-Tower Retrieval Model & vector candidate search
│   ├── ranking/
│   │   └── ranker.py           # Second-Stage Deep Ranker
│   ├── sequential/
│   │   └── gru4rec.py          # GRU4Rec session-based next-item model
│   └── serving/
│       └── api.py              # FastAPI recommendation API (/recommend, /retrieve)
├── tests/                      # Automated pytest suite
│   ├── test_data_splitter.py   # Temporal train/test split unit tests
│   ├── test_matrix_factorization.py # Matrix factorization unit tests
│   ├── test_two_tower_retrieval.py # Two-tower retrieval unit tests
│   └── test_sequential_recommender.py # GRU4Rec unit tests
├── benchmarks/                 # Comparative benchmark runner
│   └── run_benchmark.py        # Full 4-Stage architectural progression benchmark
└── docs/                       # Technical documentation
    ├── architecture.md         # Multi-stage system design specification
    └── benchmark_report.md     # Performance report & metrics defense matrix
```

---

## Running Test Suite

```bash
# Run pytest test suite
pytest tests/ -v
```

---

## Running Comparative Progression Benchmarks

```bash
# Run full architectural progression benchmark
python3 benchmarks/run_benchmark.py
```
