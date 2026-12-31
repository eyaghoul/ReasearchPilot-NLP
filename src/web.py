from ddgs import DDGS


def web_search(question, k=5):
    """Return up to k web results, or an empty list if the search fails."""
    try:
        return list(DDGS().text(question, max_results=k))
    except Exception as error:  # no connection, rate limit, no result
        print("web search failed:", error)
        return []