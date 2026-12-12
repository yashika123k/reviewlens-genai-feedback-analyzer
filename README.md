# ReviewLens: GenAI Customer Feedback Analyser

An end-to-end NLP + LLM pipeline that turns raw product reviews into weekly, decision-ready insights for a Customer Experience team.

## Business problem
An online electronics retailer receives ~10,000 product reviews a month. Leadership needs to know every week:
1. What are customers unhappy about?
2. How urgent is it?
3. Is it getting better or worse?

## What it does
- Cleans review data and estimates LLM token usage and monthly cost
- Converts reviews to embeddings (`all-MiniLM-L6-v2`) and supports semantic search
- Discovers themes without labels using K-means (silhouette-selected k) and a PCA map
- Labels sentiment, theme, urgency (1-5) and a short summary using **Gemini** with strict JSON output, temperature 0, batching, retries and rate limiting
- Falls back to a rule-based labeller if the API is unavailable
- Validates output against a schema and evaluates against gold labels, with error analysis
- Produces a dashboard (theme x sentiment, urgency, weekly trend) and an executive memo drafted from verified facts

## Results (120 gold-labelled synthetic reviews)
| Metric | Result |
|---|---|
| Sentiment accuracy | 100% |
| Theme accuracy | 99.2% |
| Urgency within +/-1 | 83.3% |
| Invalid LLM outputs | 0 |

**Key business insight:** price is the most frequent complaint (21.7% of negatives), but support has the highest urgency (3.9 / 5). Delivery and quality combine high volume with high urgency and should be fixed first.

> The data is synthetic so accuracy can be measured exactly. Real reviews will score lower; re-evaluate on a hand-labelled real sample (Amazon Reviews 2023, Flipkart).

## Tech stack
Python, pandas, NumPy, scikit-learn, sentence-transformers, Google Gemini API, matplotlib

## How to run
1. Clone the repo and install dependencies: `pip install -r requirements.txt`
2. Get a Gemini API key at https://aistudio.google.com/apikey
3. Add it as `GEMINI_API_KEY` in Colab Secrets, or in a local `.env` file (do not commit `.env`)
4. Open `ReviewLens_Final.ipynb` and run all cells

To use your own data, point `DATA_PATH` to a CSV with a `review` column (and `date` for the weekly trend).

## Limitations
- Synthetic, templated data overstates real-world accuracy
- Single language; real reviews may mix English and Hindi
- One theme per review, whereas real reviews often mention several

## Future improvements
- Multi-label themes and aspect-based sentiment
- Evaluation on real, hand-labelled data
- An "other" theme and few-shot urgency examples
- Automatic emerging-topic detection via weekly re-clustering
- Streamlit dashboard with scheduled runs
