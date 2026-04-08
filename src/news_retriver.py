from dotenv import load_dotenv
import os
import re
import asyncio
import logging
import json
import serpapi
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, BrowserConfig, CacheMode
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

from src.backend import get_news_backend
from src.prompts import build_news_extraction_prompt
from src.schemas import RunConfig

load_dotenv()

logger = logging.getLogger(__name__)

# NOTE: This is the old news retriever. Where we build a query based on the ticker symbol in the given data table.

def build_query(asset_names: list[str], start_date: str, end_date: str) -> str:
    """
    Builds a google search query to be used in serpapi.
    """
    unique_assets = set(asset_names)
    query = "("

    for asset in unique_assets:
        query += f'"{asset}" OR '

    # This is to remove the last " OR " in our query
    query = query[:-4] + ")"

    # Add the time duration
    query += f" -sports -entertainment -film -science -police after:{start_date} before:{end_date}"

    return query

def fetch_news(query: str, exclude_first_k: int = 0):
    """
    Executes the query and returns a dictionary of news content.
    """
    news_content = {}

    client = serpapi.Client(api_key=os.getenv("SERPAPI_API_KEY"))
    results = client.search({
    "engine": "google_news_light",
    "q": query
    })

    for news in results["news_results"]:
        if exclude_first_k > 0:
            exclude_first_k -= 1
            continue
        news_content[news["title"]] = news["link"]
        # Limit to 5 articles first (Remove this later)
        if len(news_content) == 5:
            break

    return news_content
    
def clean_text(text: str) -> str:
    """
    Post-processes the crawl4ai markdown output to remove leftover noise
    that content filters may miss, making it suitable for RAG context.
    """
    # Remove markdown image tags: ![alt](url)
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    # Remove markdown hyperlinks but keep the link text: [text](url) -> text
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
    # Remove bare URLs
    text = re.sub(r'https?://\S+', '', text)
    # Remove lines that are purely special characters or very short (nav artifacts)
    lines = text.splitlines()
    cleaned_lines = [
        line for line in lines
        if len(line.strip()) > 20 or line.strip() == ''
    ]
    text = '\n'.join(cleaned_lines)
    # Collapse 3+ consecutive blank lines into a single blank line
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


async def crawl_urls(urls: list[str]) -> dict[str, str]:
    """
    Async core: crawls all URLs concurrently using crawl4ai.
    Respects robots.txt and uses PruningContentFilter to strip nav/ads/boilerplate.
    Returns a mapping of URL -> cleaned text content.
    """
    # PruningContentFilter removes low text-density blocks (menus, ads, footers).
    # threshold: blocks scoring below this are pruned (0–1). 0.45 is a good default.
    # min_word_threshold: discard text blocks shorter than this word count.
    prune_filter = PruningContentFilter(
        threshold=0.45,
        threshold_type="fixed",
        min_word_threshold=15,
    )
    md_generator = DefaultMarkdownGenerator(
        content_filter=prune_filter,
        options={
            "ignore_links": False,      
            "escape_html": False,
            "body_width": 0,            
        }
    )

    browser_cfg = BrowserConfig(
        headless=True,
        user_agent=(
            "Mozilla/5.0 (compatible; CS4248-NewsBot/1.0; "
            "+https://github.com/tohpinren/cs4248-project)"
        ),
    )

    # CrawlerRunConfig: enable robots.txt checking, use cache during dev
    run_cfg = CrawlerRunConfig(
        check_robots_txt=True, # refuses to crawl if disallowed by robots.txt
        cache_mode=CacheMode.ENABLED,
        markdown_generator=md_generator,
        word_count_threshold=10,       
        page_timeout=20000,           
        wait_for_images=False,       
    )

    results: dict[str, str] = {}

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        # arun_many crawls all URLs concurrently, honouring rate limits automatically
        crawl_results = await crawler.arun_many(
            urls=urls,
            config=run_cfg,
        )

        for res in crawl_results:
            if not res.success:
                logger.warning("Failed to crawl %s: %s", res.url, res.error_message)
                results[res.url] = ""
                continue

            # Use the filtered markdown if available, fall back to raw markdown
            raw_md = res.markdown.fit_markdown or res.markdown.raw_markdown
            results[res.url] = clean_text(raw_md)

    return results

def retrieve_news_content(news_content: dict[str, str], config: RunConfig) -> dict[str, str]:
    """
    Given a dict of {title: url} (as returned by fetch_news), crawls each URL
    and returns a dict of {title: cleaned_article_text} ready for RAG context.

    Skips any URLs that are blocked by the site's robots.txt or that fail to load.
    Uses crawl4ai with PruningContentFilter to strip ads/nav/boilerplate and
    caches responses locally so repeated calls don't hammer the servers.

    Args:
        news_content: dict mapping article title -> article URL.

    Returns:
        dict mapping article title -> dict containing 'text' (cleaned article text)
        and 'extracted_info' (parsed JSON from LLM).
        Titles whose URLs could not be fetched are mapped to empty strings/dicts.
    """
    if not news_content:
        return {}

    titles = list(news_content.keys())
    urls = [news_content[t] for t in titles]

    url_to_text = asyncio.run(crawl_urls(urls))

    results = {}
    for title, url in zip(titles, urls):
        text = url_to_text.get(url, "")
        extracted_info = extract_events_and_ner(text, config) if text else {}
        results[title] = {
            "extracted_info": extracted_info
        }

    return results

def extract_events_and_ner(news_text: str, config: RunConfig | None = None) -> dict:
    """
    Extracts key events and performs NER on the provided news text using an LLM.

    Args:
        news_text: The cleaned text of the news article.
        config: Optional RunConfig to override default generation parameters.
                If not provided, a default config using google/gemini-2.5-flash is used.

    Returns:
        A dictionary containing the parsed JSON output from the LLM, maintaining the schema
        defined in the prompt (overall summary, sentiment, company impacted, and key events).
    """
    messages = build_news_extraction_prompt(news_text)
    backend = get_news_backend(config)
    
    logger.info("Executing NER and event extraction via LLM...")
    output = backend.generate(messages, config)

    if output.error:
        logger.error(f"Event extraction failed: {output.error}")
        return {}

    raw_text = output.text.strip()

    # Remove markdown code block markers if present
    raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text)
    raw_text = re.sub(r'\s*```$', '', raw_text)

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse event extraction JSON: {e}\nRaw output: {raw_text}")
        return {}
