"""Query -> category of the PAST WORK the caller wants to find (same fixed list as episode categories)."""
from .episodes import CATEGORIES
from .llm import llm

PROMPT = """사용자가 과거 작업 기록을 찾으려 한다. 사용자가 **찾으려는 과거 작업**이 어떤 종류였는지 카테고리를 고르라.
'가져와줘/알려줘/찾아줘' 같은 요청 행위 자체는 분류 대상이 아니다(그래서 research는 과거 작업 자체가 조사·분석이었을 때만 고른다).
카테고리: {cats}
JSON만 출력: {{"code":"..","confidence":0.0~1.0,"alternatives":[".."]}}
요청: {q}"""

def classify(q):
    res, cost = llm(PROMPT.format(cats=', '.join(f'{k}={v}' for k, v in CATEGORIES.items()), q=q), 'classify')
    code = res.get('code') if res.get('code') in CATEGORIES else None
    return {'code': code, 'label': CATEGORIES.get(code), 'source': 'auto', 'confidence': res.get('confidence'),
            'alternatives': [a for a in res.get('alternatives', []) if a in CATEGORIES and a != code]}, cost
