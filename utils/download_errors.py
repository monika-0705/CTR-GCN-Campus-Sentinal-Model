def classify_error(err_str: str) -> str:
    err_lower = err_str.lower()
    
    permanent_keywords = ["video unavailable", "private video", "copyright claim", "account has been terminated", "sign in to confirm your age", "premieres in", "no longer available"]
    for kw in permanent_keywords:
        if kw in err_lower:
            return "permanent"
            
    temporary_keywords = ["timeout", "connection refused", "network is unreachable", "connection reset", "500", "502", "503", "504"]
    for kw in temporary_keywords:
        if kw in err_lower:
            return "temporary"
            
    return "unknown"
