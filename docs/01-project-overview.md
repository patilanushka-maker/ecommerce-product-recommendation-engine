# 01 — Project Overview

> **Status:** Completed (Phases 1–19). Core pipeline, FastAPI backend, React frontend, and offline unseen-item evaluation are implemented and verified; brand diversity caps and epsilon-greedy exploration remain documented future improvements.

## 1. Introduction

The **E-Commerce Product Recommendation Engine** is a full-stack Python, Data Structures & Algorithms (DSA), and Machine Learning portfolio project. It is designed to replicate the multi-stage recommendation pipeline used in modern production e-commerce platforms — moving from raw user clickstream events and product catalogs to personalized, diverse, low-latency product recommendations served via a REST API and visualized in a React web application.

## 2. Problem Statement

Modern e-commerce catalogs contain thousands to millions of products. Shoppers struggle to discover relevant items when browsing static lists or generic "best sellers," while single-strategy recommenders suffer from well-known limitations:
- **Pure collaborative filtering** fails on new users and newly listed items (cold-start problem).
- **Pure content-based filtering** creates narrow "filter bubbles" and misses cross-category purchasing patterns.
- **Unconstrained ML ranking** can over-concentrate recommendations on a single brand or category and never explore new items.

This project addresses these challenges through a **multi-stage hybrid architecture**: fast candidate retrieval across multiple signals (collaborative co-occurrence, content TF-IDF, FAISS vector search, and popularity fallback), followed by candidate fusion, learning-to-rank with LightGBM LambdaMART, and post-processing for diversity and exploration.

## 3. Project Objectives

1. **Ingest & Validate Data:** Load and strictly validate user interaction logs (`events.csv`) and product metadata (`items.csv`).
2. **Implicit Feedback Modeling:** Convert raw events (`view`, `cart`, `purchase`) into weighted implicit preference signals (`1`, `3`, `5`).
3. **Feature Engineering:** Compute leakage-free user, item, and user-item interaction features stored in an organized feature store.
4. **Multi-Source Candidate Generation:** Retrieve candidate products using item-item co-occurrence, TF-IDF content similarity, FAISS nearest-neighbor search, and a popularity/category fallback.
5. **Candidate Fusion:** Merge and deduplicate candidates across sources using configurable weights.
6. **Learning-to-Rank:** Train and serve a LightGBM LambdaMART model optimizing NDCG@5 and NDCG@10.
7. **Post-Processing:** Enforce category and brand diversity caps, filter ineligible products, and apply epsilon-greedy exploration.
8. **API Serving:** Expose recommendations and health checks via a FastAPI backend with schema validation and latency tracking.
9. **Interactive Frontend:** Build a React web interface for personalized home feeds, product details with similar items, and recommendation results.
10. **Rigorous Evaluation:** Measure offline ranking quality (`Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`) chronologically and run a controlled bandit simulation comparing epsilon-greedy vs. greedy-only selection.
11. **Cold-Start Handling:** Gracefully serve meaningful recommendations for unknown users and brand-new products.

## 4. Industry Relevance

Production recommendation systems (e.g., Amazon, Flipkart, Shopify, Netflix, YouTube) almost universally follow a **two-stage (or multi-stage) funnel**:
1. **Retrieval (Candidate Generation):** Narrow a large catalog down to a few hundred plausible items in milliseconds using inverted indexes, co-occurrence tables, and Approximate Nearest Neighbor (ANN) indexes like FAISS.
2. **Scoring & Ranking:** Apply a rich Gradient Boosted Decision Tree (GBDT) ranker such as LightGBM LambdaMART over the small candidate set using user, item, and cross features.
3. **Re-Ranking / Business Rules (Post-Processing):** Apply diversity constraints, deduplication, inventory/eligibility filters, and exploration before returning results to the client.

Building this full pipeline end-to-end demonstrates practical mastery of DSA, ML engineering, backend API design, and frontend integration.

## 5. Out-of-Scope / Non-Goals

- Real-time distributed streaming (e.g., Kafka/Flink) or multi-node GPU training clusters.
- Online A/B testing with real shoppers; **no claims of real-world CTR, ATC, or GMV lift** will be made without live experiments.
- Storage or processing of real customer Personally Identifiable Information (PII).
