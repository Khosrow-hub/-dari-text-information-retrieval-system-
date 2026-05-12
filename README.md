# Dari Text Search Model for Information Retrieval

This project is a thesis-based implementation of a Dari text search and information retrieval system developed using Python. The main objective of this project is to improve the accuracy of text search in the Dari language by applying classical information retrieval techniques.

## Project Overview

Many traditional text search systems rely on direct keyword matching, which often produces inaccurate or irrelevant results, especially in low-resource languages such as Dari. This project proposes an improved search model that combines statistical text processing and vector-based retrieval methods to enhance search quality.

The system performs preprocessing on Dari text data, analyzes word structures using n-gram techniques, applies TF-IDF weighting for term importance, represents documents using the Vector Space Model, and calculates similarity between user queries and documents using Cosine Similarity.

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- Plotly / Matplotlib
- Natural Language Processing (NLP)

## Methods Implemented

- Text preprocessing
- n-gram analysis
- TF-IDF weighting
- Vector Space Model (VSM)
- Cosine Similarity
- Simple keyword matching comparison

## Features

- Dari text search interface
- User query processing
- Retrieval of relevant documents
- Similarity score calculation
- Comparison between simple search and proposed method
- Performance visualization with charts

## Dataset

The system uses a custom Dari text dataset prepared for experimental evaluation in this research.

## Research Objective

The purpose of this research is to design and implement an effective text retrieval model for the Dari language and evaluate whether combining n-gram and Vector Space Model techniques improves search accuracy compared to simple search methods.

## How to Run

Install required packages:

```bash
pip install -r requirements.txt

DARI_SEARCH_MODEL/
│
├── screenshots/
├── app.py
├── comparison_charts.py
├── dari_text_dataset.csv
├── README.md
├── requirements.txt
└── .gitignore