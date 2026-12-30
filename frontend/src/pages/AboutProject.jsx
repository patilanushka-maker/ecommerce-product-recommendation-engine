const ARCHITECTURE_TOPICS = [
  {
    title: 'Collaborative Filtering (Item-Item Co-Occurrence)',
    body: 'Identifies products frequently interacted with by the same shoppers during the historical training window using sparse pair counting and cosine-style normalization.',
  },
  {
    title: 'Content-Based Filtering & TF-IDF',
    body: 'Converts product titles, categories, brands, descriptions, and tags into L2-normalized sparse TF-IDF vectors so even brand-new cold-start products receive similar neighbours.',
  },
  {
    title: 'FAISS Vector Retrieval',
    body: 'Projects TF-IDF vectors via TruncatedSVD into 64-dimensional L2-normalized float32 embeddings indexed in FAISS IndexFlatIP for exact inner-product cosine similarity retrieval.',
  },
  {
    title: 'Popularity Fallback',
    body: 'Computes training-only global and per-category weighted popularity (view=1, cart=3, purchase=5) to support cold-start users, unknown users, and backfill after diversity caps.',
  },
  {
    title: 'Hybrid Candidate Fusion',
    body: 'Merges candidates from all four sources using weighted reciprocal rank normalization (1 / rank) so incompatible raw score scales are combined cleanly and deduplicated.',
  },
  {
    title: 'LightGBM LambdaMART Ranking',
    body: 'Scores candidate pairs using 28 leakage-safe historical numerical features with a listwise LGBMRanker (objective="lambdarank") trained strictly on chronological splits.',
  },
  {
    title: 'Recommendation Post-Processing',
    body: 'Excludes previously seen items and invalid catalogue IDs, enforces configurable category diversity limits, applies top-N truncation, and separates LightGBM scores from popularity fallback scores.',
  },
];

const TECH_STACK = [
  'Python',
  'Pandas',
  'NumPy',
  'scikit-learn',
  'LightGBM',
  'FAISS',
  'FastAPI',
  'React',
  'JavaScript',
  'CSS',
  'Vite',
  'Pytest',
];

export default function AboutProject() {
  return (
    <div className="page section">
      <div className="container">
        <div className="page-header">
          <div>
            <h1 className="page-title">About the Project</h1>
            <p className="page-subtitle">
              An end-to-end hybrid e-commerce recommendation engine built for portfolio
              demonstration using Python, DSA, Machine Learning, FastAPI, and React.
            </p>
          </div>
        </div>

        <section className="about-notice">
          <strong>Synthetic Data Disclosure:</strong> All users, products, and interaction logs in
          this application are deterministically generated synthetic data (seed 42). No real
          customer personal information is used, and no real-world commercial metrics are claimed.
        </section>

        <section className="about-section">
          <h2 className="section-title">How the Recommendation Pipeline Works</h2>
          <div className="grid grid-2">
            {ARCHITECTURE_TOPICS.map((topic) => (
              <article key={topic.title} className="card">
                <h3 className="card-title">{topic.title}</h3>
                <p className="card-body">{topic.body}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="about-section">
          <h2 className="section-title">Technology Stack</h2>
          <div className="tech-list">
            {TECH_STACK.map((tech) => (
              <span key={tech} className="tech-pill">
                {tech}
              </span>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
