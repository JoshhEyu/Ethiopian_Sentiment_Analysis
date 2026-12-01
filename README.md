# Unsupervised Sentiment Analysis of Ethiopian Social Media Comments

## Project Overview

This project investigates whether unsupervised machine learning algorithms can discover meaningful sentiment-related patterns in Ethiopian social media comments.

The study uses publicly available YouTube comments from three Ethiopian media sources:

- Ethiopian Broadcasting Corporation (EBC)
- Ethiopian News Agency (ENA)
- Fana Television

Three clustering algorithms are implemented and compared:

1. K-Means
2. K-Medoids
3. Agglomerative Hierarchical Clustering

The main objective is to explore whether these algorithms can group comments into patterns associated with positive, negative, and neutral sentiment, and to evaluate the quality and limitations of the resulting clusters.

**Important:** This is an unsupervised learning project. Sentiment labels were not used to train the clustering algorithms. Manual sentiment annotations were used separately for validation and interpretation.

## Research Objectives

- Collect and prepare Ethiopian social media comments from multiple sources.
- Explore multilingual and mixed-script text data.
- Transform text into numerical representations using TF-IDF.
- Implement K-Means, K-Medoids, and Agglomerative Hierarchical Clustering.
- Compare clustering quality using internal evaluation metrics.
- Manually review a sample of comments to investigate sentiment patterns.
- Compare algorithmic clusters with manually annotated sentiment.
- Examine representative comments, dominant terms, and source-level patterns.
- Discuss the limitations of unsupervised sentiment analysis in multilingual settings.

## Dataset

### Data sources

| Source | Platform |
|---|---|
| EBC | YouTube |
| ENA | YouTube |
| Fana Television | YouTube |

Comments were collected using the YouTube Data API v3. See [DATA_COLLECTION.md](DATA_COLLECTION.md) for the collection methodology, source selection, collection period, dataset statistics, and limitations.

### Dataset statistics

| Description | Count |
|---|---:|
| Original collected comments | 5,200 |
| Unique comment IDs | 5,200 |
| Source channels | 3 |
| Videos represented | 102 |
| Cleaned comments | 5,198 |
| Comments with word tokens | 4,809 |
| Emoji-only comments retained | 389 |
| Manually reviewed sentiment sample | 90 |
| Clear sentiment labels used for validation | 77 |

The cleaned dataset retains the original comment text and includes normalized text, tokens, token counts, collection metadata, and an emoji-only indicator.

Two truly empty non-emoji comments were removed during preprocessing. Emoji-only comments were retained in the cleaned dataset but were not included in the word-based TF-IDF matrix.

### Dataset fields

The collected data includes:

- Comment identifier
- Original comment text
- Publication date
- Platform and media source
- Source video URL and video identifier
- Collection timestamp
- Collection method

The language field is currently marked `unknown` in the cleaned dataset. Manual language-review samples were prepared separately, but complete language identification was not achieved.

### Data availability

Research data is maintained separately from source code. The raw dataset, cleaned dataset, and manual annotation files are not automatically included in the public Git repository.

Any dataset publication should be subject to appropriate privacy, platform-policy, and research-data review.

## Methodology

### 1. Data preprocessing

The preprocessing workflow includes:

- Unicode NFKC normalization.
- Removal of URLs, email addresses, and mentions.
- Lowercasing where applicable.
- Punctuation and symbol normalization.
- Tokenization.
- Identification and retention of emoji-only comments.
- Removal of truly empty non-emoji comments.
- Preservation of original comment text.

The project retains separate raw and processed datasets.

**Preprocessing limitations:** Complete language-specific preprocessing, stop-word removal, stemming, and lemmatization were not implemented. The analysis therefore does not claim that all multilingual text has been linguistically normalized.

### 2. Feature extraction

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert textual comments into numerical feature vectors.

Configuration:

| Parameter | Value |
|---|---|
| N-gram range | (1, 2) |
| Maximum features | 20,000 |
| Minimum document frequency | 1 |
| Maximum document frequency | 1.0 |
| Sublinear term frequency | Enabled |

The resulting sparse matrix contains:

- Comments: 4,809
- Features: 20,000
- Non-zero values: 92,602
- Matrix dimensions: 4,809 × 20,000

The TF-IDF matrix and fitted vectorizer are saved in the `models/` directory.

### 3. Clustering algorithms

All three algorithms were configured to produce three clusters.

**K-Means**

- Number of clusters: 3
- Initialization: k-means++
- Number of initializations: 10
- Random state: 42

**K-Medoids**

- Number of clusters: 3
- Distance: Cosine distance
- Initialization: k-medoids++
- Method: Alternate

**Agglomerative Hierarchical Clustering**

- Number of clusters: 3
- Distance: Cosine distance
- Linkage: Average
- Precomputed distance matrix

The algorithms use the same TF-IDF feature representation, although their distance and optimization approaches differ.

### 4. Cluster interpretation and sentiment validation

Cluster interpretation was performed using:

- Cluster sizes and proportions.
- Dominant TF-IDF terms.
- Representative comments.
- Word clouds.
- Dimensionality-reduction visualization.
- Manual inspection of representative comments.

A manually reviewed sample of 90 comments was used for sentiment validation.

The sample was stratified across the three K-Means clusters and the three media sources:

3 clusters × 3 sources × 10 comments = 90 comments.

Manual labels:

- Positive
- Negative
- Neutral
- Mixed
- Unclear

Mixed and unclear labels were excluded from the three-class ARI/NMI validation. This left 77 comments with clear positive, negative, or neutral labels.

Manual sentiment annotations were not used to fit the clustering algorithms.

## Experimental Results

### 1. Internal clustering evaluation

The following metrics were calculated:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Model fitting time

| Algorithm | Silhouette | Davies-Bouldin | Calinski-Harabasz | Fit time (seconds) |
|---|---:|---:|---:|---:|
| K-Means | 0.009059 | 4.015072 | 139.332475 | 0.227680 |
| K-Medoids | 0.004042 | 4.842642 | 60.517394 | 0.596680 |
| Agglomerative Hierarchical | 0.004048 | 5.339540 | 2.295400 | 1.102264 |

K-Means achieved the strongest results across these three internal metrics.

However, all silhouette scores are close to zero, indicating weak cluster separation. Therefore, the results do not demonstrate strongly separated natural groups.

**Metric-space qualification:** Silhouette scores were calculated using cosine distance on the original sparse TF-IDF representation. Davies-Bouldin and Calinski-Harabasz scores were calculated using a 100-component TruncatedSVD representation. These metrics therefore use different feature spaces and should be interpreted with that limitation in mind.

The SVD representation explained approximately 16.73% of the original variance.

### 2. Cluster distribution

| Algorithm | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---:|---:|---:|
| K-Means | 809 | 3,087 | 913 |
| K-Medoids | 3,751 | 178 | 880 |
| Agglomerative Hierarchical | 179 | 4,629 | 1 |

The hierarchical result is particularly imbalanced, with one cluster containing only one comment.

This suggests that the selected configuration did not produce a balanced three-group partition.

### 3. Manual sentiment validation

Agreement between clustering assignments and manually annotated sentiment was evaluated using Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI).

| Algorithm | ARI | NMI |
|---|---:|---:|
| K-Means | 0.0314 | 0.0649 |
| K-Medoids | 0.0997 | 0.0772 |
| Agglomerative Hierarchical | 0.0000 | 0.0000 |

K-Medoids achieved the highest ARI and NMI, but the agreement remained weak.

These values measure agreement between cluster assignments and manual sentiment labels; they are not classification accuracy scores.

The hierarchical comparison also has a coverage limitation: all 77 manually reviewed clear-label comments belonged to its largest cluster. Its other two clusters were not represented in this validation sample.

### 4. Manual sentiment distribution

The 90 manually reviewed comments were distributed as follows:

| Sentiment | Count | Percentage |
|---|---:|---:|
| Positive | 44 | 48.9% |
| Negative | 25 | 27.8% |
| Mixed | 9 | 10.0% |
| Neutral | 8 | 8.9% |
| Unclear | 4 | 4.4% |

These figures describe the reviewed sample, not the sentiment distribution of the entire 5,200-comment dataset.

### 5. Sentiment patterns by source

The manually reviewed sample contained 30 comments from each source.

| Source | Positive | Negative | Neutral | Mixed | Unclear |
|---|---:|---:|---:|---:|---:|
| EBC | 19 | 5 | 2 | 4 | 0 |
| ENA | 8 | 14 | 4 | 2 | 2 |
| Fana | 17 | 6 | 2 | 3 | 2 |

Positive sentiment was most frequent in the reviewed EBC and Fana samples, while negative sentiment was most frequent in the reviewed ENA sample.

These are descriptive findings from a small manually reviewed sample. They should not be generalized to the entire audience of any media source.

### 6. Interpretation

The experiments suggest that the clustering algorithms may organize comments according to language, writing style, comment length, and subject matter rather than sentiment alone.

The manually reviewed representative comments show a mixture of positive, negative, neutral, and mixed opinions within the same clusters.

This helps explain why the agreement between unsupervised clusters and manual sentiment labels is weak.

The results demonstrate an important challenge: discovering groups in multilingual social media text does not necessarily mean discovering sentiment categories.

## Visualizations

The project includes the following figures:

### Clustering comparison

![Clustering comparison](results/figures/clustering_comparison_svd.png)

### K-Means cluster word clouds

![K-Means word clouds](results/figures/kmeans_cluster_wordclouds.png)

### Hierarchical clustering dendrogram

![Hierarchical dendrogram](results/figures/hierarchical_dendrogram_sample.png)

### Sentiment distribution by source

![Sentiment distribution by source](results/figures/sentiment_distribution_by_source.png)

### Weekly comments by source

![Weekly comments by source](results/figures/weekly_comments_by_source.png)

The weekly chart represents comment collection activity by publication week, not weekly sentiment trends.

## Project Structure

```text
Ethiopian_Sentiment_Analysis/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotated/
│
├── models/
│   └── .gitkeep
│
├── results/
│   ├── figures/
│   └── tables/
│
├── src/
│   ├── analysis/
│   ├── clustering/
│   ├── data_collection/
│   ├── experiments/
│   ├── feature_extraction/
│   ├── preprocessing/
│   └── visualization/
│
├── .env.example
├── .gitignore
├── DATA_COLLECTION.md
├── README.md
└── requirements.txt
```

## Installation and Setup

### Requirements

- Python 3.11
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/JoshhEyu/Ethiopian_Sentiment_Analysis.git
cd Ethiopian_Sentiment_Analysis
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Prepare the data

Place the research datasets in their corresponding directories:

- `data/raw/`
- `data/processed/`
- `data/annotated/`

The raw and processed research datasets are not automatically supplied by the public repository.

## Running the Project

Run commands from the project root.

### 1. Collect YouTube comments

```powershell
python src/data_collection/collect_youtube_comments.py
```

The YouTube comment collection workflow requires an authorized YouTube Data API v3 key. Copy `.env.example` to `.env` in the project root, then replace the placeholder with your own key: `YOUTUBE_API_KEY=your_actual_youtube_data_api_key`. The collection script loads this variable using python-dotenv. Never commit `.env` or API keys; `.env` is excluded by `.gitignore`.

Do not commit API keys or other secrets.

### 2. Preprocess comments

```powershell
python src/preprocessing/preprocess_comments.py
```

### 3. Extract TF-IDF features

```powershell
python src/feature_extraction/extract_tfidf.py
```

### 4. Run clustering

```powershell
python src/clustering/cluster_comments.py
```

### 5. Generate visualizations

```powershell
python src/visualization/visualize_clusters.py
python src/visualization/create_wordclouds.py
python src/visualization/create_hierarchical_dendrogram.py
python src/visualization/sentiment_by_source_chart.py
python src/visualization/weekly_comments_by_source.py
```

### 6. Run analysis and validation

```powershell
python src/analysis/representative_comments.py
python src/analysis/inspect_representative_topics.py
python src/analysis/sentiment_by_source.py
python src/analysis/evaluate_sentiment_validation.py
```

The scripts expect the corresponding datasets and intermediate outputs to be available in the project directories.

## Limitations

This study has several limitations:

1. **Language identification:** Complete language identification was not achieved. The cleaned dataset currently uses `unknown` for its language field.
2. **Multilingual preprocessing:** Language-specific tokenization, stop-word removal, stemming, and lemmatization were not fully implemented.
3. **Sentiment ambiguity:** Sarcasm, irony, political context, mixed opinions, and culturally specific expressions make sentiment interpretation difficult.
4. **Unsupervised clustering:** The algorithms discover numerical groupings, not guaranteed sentiment categories.
5. **Weak sentiment agreement:** ARI and NMI results indicate limited agreement between clusters and manually reviewed sentiment.
6. **Manual validation sample:** Only 90 comments were reviewed, and the sample was stratified by K-Means cluster and source rather than randomly selected from the entire dataset.
7. **Source coverage:** Only three YouTube media sources were included.
8. **Collection bias:** Video selection and API collection limits mean the dataset is not a complete or probability-based sample of Ethiopian social media.
9. **Hierarchical clustering imbalance:** The selected configuration produced one cluster containing a single comment.
10. **Evaluation timing:** Reported fitting times exclude some preprocessing, distance-matrix construction, and evaluation operations.
11. **Metric representation:** Internal evaluation metrics were calculated in different feature spaces, limiting direct comparison.

## Conclusion

This project implemented and compared K-Means, K-Medoids, and Agglomerative Hierarchical Clustering on a dataset of Ethiopian YouTube comments.

K-Means achieved the strongest internal clustering metrics, while K-Medoids showed the highest agreement with the manually reviewed sentiment sample. Nevertheless, sentiment agreement was weak across all three algorithms.

The findings demonstrate that unsupervised clustering of multilingual Ethiopian social media comments is challenging. Clusters may reflect language, text structure, and discussion topics rather than sentiment alone.

The study provides a foundation for further work involving improved multilingual preprocessing, more comprehensive language identification, larger manual validation samples, and language-aware sentiment analysis.

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Scikit-learn-extra
- Matplotlib
- Seaborn
- WordCloud
- YouTube Data API v3

## Research Documentation

For further details about the data collection process, see:

[DATA_COLLECTION.md](DATA_COLLECTION.md)

---

**Project:** Unsupervised Sentiment Analysis of Ethiopian Social Media Comments

**Algorithms:** K-Means, K-Medoids, Agglomerative Hierarchical Clustering

**Feature extraction:** TF-IDF

**Validation:** Manual sentiment annotation, ARI, and NMI
