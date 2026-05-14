"""
News Analyser - Flask Backend
-------------------------------
This app:
  1. Fetches today's top 10 headlines from NewsAPI
  2. Sends those headlines to Claude (Anthropic API)
  3. Claude returns: top 3 stories, key themes, and a world summary
  4. The frontend displays everything on one beautiful page

Run with: python3 app.py
Then open: http://127.0.0.1:8080
"""

from flask import Flask, render_template, jsonify
import requests
import anthropic
import os
import json
from dotenv import load_dotenv

# Load secrets from .env file
load_dotenv()

app = Flask(__name__)

NEWSAPI_KEY      = os.getenv('NEWSAPI_KEY')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')

# Official Anthropic SDK client — uses the API key automatically
claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# The instructions we give Claude every time.
# We mark it with cache_control so the Anthropic API caches it
# (prompt caching means we don't re-send these tokens every request — saves cost).
SYSTEM_PROMPT = """You are a world news analyst. When given today's top headlines, \
respond ONLY with a valid JSON object — no markdown, no code fences, no extra text. \
Use this exact structure:
{
  "top_stories": [
    {"title": "headline text", "reason": "why this story matters in 1-2 sentences"},
    {"title": "headline text", "reason": "why this story matters in 1-2 sentences"},
    {"title": "headline text", "reason": "why this story matters in 1-2 sentences"}
  ],
  "key_themes": ["Theme 1", "Theme 2", "Theme 3", "Theme 4"],
  "world_summary": "A single sentence capturing the overall state of the world today."
}"""


# ── Helpers ────────────────────────────────────────────────────────────────────

def fetch_headlines():
    """
    Calls NewsAPI to get the top 10 US headlines of the day.
    Returns a list of article dictionaries.
    """
    params = {
        'country': 'us',
        'pageSize': 10,
        'apiKey': NEWSAPI_KEY,
    }
    resp = requests.get('https://newsapi.org/v2/top-headlines', params=params, timeout=10)
    articles = resp.json().get('articles', [])
    # Filter out placeholder "[Removed]" articles that NewsAPI sometimes returns
    return [a for a in articles if a.get('title') and '[Removed]' not in a['title']][:10]


def analyse_with_claude(articles):
    """
    Sends the list of headlines to Claude and asks for a structured JSON analysis.

    Key technique — prompt caching:
      We add cache_control to the system prompt so the Anthropic API
      caches those tokens. On repeated calls within 5 minutes, we get
      a big discount on input token cost.

    Returns a dict with keys: top_stories, key_themes, world_summary
    """
    # Build a numbered list of headline titles for Claude to read
    headlines_text = '\n'.join(
        f"{i + 1}. {a['title']}" for i, a in enumerate(articles)
    )

    response = claude.messages.create(
        model='claude-sonnet-4-20250514',
        max_tokens=1024,
        # System prompt with cache_control — Anthropic caches this prefix
        # so we don't pay full input tokens on every call
        system=[
            {
                'type': 'text',
                'text': SYSTEM_PROMPT,
                'cache_control': {'type': 'ephemeral'},  # 5-minute cache TTL
            }
        ],
        messages=[
            {
                'role': 'user',
                'content': f"Here are today's top headlines:\n\n{headlines_text}\n\nProvide your analysis as JSON.",
            }
        ],
    )

    # Claude returns its answer in response.content[0].text
    raw_json = response.content[0].text.strip()
    return json.loads(raw_json)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/api/analyse')
def analyse():
    """
    Main data endpoint called by the frontend JavaScript.
    Fetches headlines, runs Claude analysis, and returns everything as JSON.
    """
    try:
        # Step 1: Get headlines from NewsAPI
        articles = fetch_headlines()
        if not articles:
            return jsonify({'error': 'Could not fetch headlines from NewsAPI'}), 500

        # Step 2: Run Claude analysis
        analysis = analyse_with_claude(articles)

        # Step 3: Return headlines + analysis together
        return jsonify({
            'headlines': [
                {
                    'title':       a['title'],
                    'source':      a.get('source', {}).get('name', 'Unknown'),
                    'url':         a.get('url', '#'),
                    'publishedAt': a.get('publishedAt', ''),
                    'image':       a.get('urlToImage', ''),
                }
                for a in articles
            ],
            'analysis': analysis,
        })

    except json.JSONDecodeError:
        return jsonify({'error': 'Claude returned invalid JSON — try again'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    print(f'Starting News Analyser → http://127.0.0.1:{port}')
    app.run(host='0.0.0.0', port=port, debug=False)
