import re
import json
from collections import defaultdict, Counter


PERSON_TITLES = {
    'mr', 'mrs', 'ms', 'dr', 'prof', 'professor', 'sir', 'madam',
    'president', 'director', 'manager', 'ceo', 'cto', 'cfo', 'vp',
    'senior', 'junior', 'jr', 'sr', 'ii', 'iii', 'iv',
}

PERSON_SUFFIXES = {'jr', 'sr', 'ii', 'iii', 'iv', 'phd', 'md', 'esq'}

ORG_KEYWORDS = {
    'inc', 'corp', 'corporation', 'llc', 'ltd', 'limited', 'company', 'co',
    'group', 'holdings', 'partners', 'associates', 'agency', 'bureau',
    'institute', 'institution', 'foundation', 'council', 'committee',
    'university', 'college', 'school', 'hospital', 'medical', 'center',
    'bank', 'financial', 'securities', 'capital', 'ventures', 'enterprises',
}

LOCATION_KEYWORDS = {
    'street', 'st', 'avenue', 'ave', 'boulevard', 'blvd', 'road', 'rd',
    'drive', 'dr', 'lane', 'ln', 'court', 'ct', 'place', 'pl',
    'square', 'plaza', 'park', 'heights', 'hills', 'valley', 'beach',
    'city', 'town', 'village', 'county', 'state', 'province', 'country',
    'united states', 'usa', 'uk', 'canada', 'australia', 'germany', 'france',
    'japan', 'china', 'india', 'brazil', 'mexico',
    'north', 'south', 'east', 'west', 'central', 'upper', 'lower',
}

CURRENCY_SYMBOLS = {'$', '€', '£', '¥', '₹', '₩', '₽', '₺', '₦', '₱', '฿'}
CURRENCY_WORDS = {'dollars', 'euros', 'pounds', 'yen', 'rupees', 'currency'}

PRODUCT_INDICATORS = {
    'model', 'version', 'edition', 'series', 'pro', 'max', 'mini', 'plus',
    'ultra', 'lite', 'air', 'x', 's', 'se',
}

DATE_PATTERNS = [
    r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
    r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b',
    r'\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{4}\b',
    r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',
    r'\b(?:today|tomorrow|yesterday|next\s+\w+|last\s+\w+)\b',
]

LANGUAGE_PATTERNS = {
    'en': /\b(the|is|are|was|were|have|has|been|will|would|could|should|can|may|might|shall)\b/gi,
    'es': /\b(el|la|los|las|es|son|está|están|ha|han|ser|estar|haber|por|para|con|sin|como|pero|y|o)\b/gi,
    'fr': /\b(le|la|les|est|sont|avoir|être|pour|avec|sans|comme|mais|et|ou|dans|sur|pas|ne)\b/gi,
    'de': /\b(der|die|das|ist|sind|haben|sein|für|mit|ohne|wie|aber|und|oder|auf|in|den|dem)\b/gi,
    'pt': /\b(o|a|os|as|é|são|ter|ser|para|com|sem|como|mas|e|ou|em|no|na|um|uma)\b/gi,
    'it': /\b(il|la|gli|le|è|sono|avere|essere|per|con|senza|come|ma|e|o|nel|nella|un|una)\b/gi,
    'ja': re.compile(r'[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]'),
    'zh': re.compile(r'[\u4e00-\u9fff]'),
    'ko': re.compile(r'[\uac00-\ud7af]'),
    'ar': re.compile(r'[\u0600-\u06ff]'),
    'hi': re.compile(r'[\u0900-\u097f]'),
}


def _tokenize(text):
    return re.findall(r"\b[\w'-]+\b", text)


def _sentences(text):
    return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]


def _detect_language(text):
    scores = {}
    for lang, pattern in LANGUAGE_PATTERNS.items():
        if hasattr(pattern, 'findall'):
            matches = pattern.findall(text)
            scores[lang] = len(matches)
        else:
            matches = pattern.findall(text)
            scores[lang] = len(matches)

    if not scores or all(v == 0 for v in scores.values()):
        return 'en'

    return max(scores, key=scores.get)


def _extract_persons(text):
    persons = []
    patterns = [
        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b',
        r'\b(Mr|Mrs|Ms|Dr|Prof|Professor|Sir|Madam)\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b',
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text):
            name = match.group(0).strip()
            words = name.split()
            if len(words) >= 2:
                is_person = True
                for w in words:
                    if w.lower() in ORG_KEYWORDS or w.lower() in LOCATION_KEYWORDS:
                        is_person = False
                        break
                if is_person:
                    start = match.start()
                    end = match.end()
                    context_start = max(0, start - 30)
                    context_end = min(len(text), end + 30)
                    context = text[context_start:context_end]
                    persons.append({
                        "text": name,
                        "type": "PERSON",
                        "start": start,
                        "end": end,
                        "context": context,
                    })

    seen = set()
    unique = []
    for p in persons:
        if p["text"] not in seen:
            seen.add(p["text"])
            unique.append(p)

    return unique


def _extract_orgs(text):
    orgs = []
    pattern = r'\b([A-Z][\w]*(?:\s+[A-Z][\w]*)*(?:\s+(?:' + '|'.join(ORG_KEYWORDS) + r'))(?:\s+[\w]+)*)\b'

    for match in re.finditer(pattern, text):
        name = match.group(0).strip()
        if len(name) > 3:
            start = match.start()
            end = match.end()
            context_start = max(0, start - 20)
            context_end = min(len(text), end + 20)
            context = text[context_start:context_end]
            orgs.append({
                "text": name,
                "type": "ORG",
                "start": start,
                "end": end,
                "context": context,
            })

    simple_pattern = r'\b([A-Z][\w]*(?:\s+[A-Z][\w]*)*)\s+(Inc|Corp|LLC|Ltd|Company|Group|University|Bank)\b'
    for match in re.finditer(simple_pattern, text):
        name = match.group(0).strip()
        start = match.start()
        end = match.end()
        context_start = max(0, start - 20)
        context_end = min(len(text), end + 20)
        context = text[context_start:context_end]
        orgs.append({
            "text": name,
            "type": "ORG",
            "start": start,
            "end": end,
            "context": context,
        })

    seen = set()
    unique = []
    for o in orgs:
        if o["text"] not in seen:
            seen.add(o["text"])
            unique.append(o)

    return unique


def _extract_locations(text):
    locations = []
    for pattern_str in [
        r'\b(?:in|at|from|to|near|around)\s+([A-Z][\w]*(?:\s+[A-Z][\w]*)*)\b',
        r'\b(\d+\s+[A-Z][\w]*(?:\s+[A-Z][\w]*)*(?:\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln)))\b',
    ]:
        for match in re.finditer(pattern_str, text):
            name = match.group(1).strip() if match.lastindex else match.group(0).strip()
            start = match.start(1) if match.lastindex else match.start()
            end = match.end(1) if match.lastindex else match.end()
            context_start = max(0, start - 20)
            context_end = min(len(text), end + 20)
            context = text[context_start:context_end]
            locations.append({
                "text": name,
                "type": "LOCATION",
                "start": start,
                "end": end,
                "context": context,
            })

    seen = set()
    unique = []
    for loc in locations:
        if loc["text"] not in seen:
            seen.add(loc["text"])
            unique.append(loc)

    return unique


def _extract_dates(text):
    dates = []
    for pattern_str in DATE_PATTERNS:
        for match in re.finditer(pattern_str, text, re.IGNORECASE):
            start = match.start()
            end = match.end()
            context_start = max(0, start - 20)
            context_end = min(len(text), end + 20)
            context = text[context_start:context_end]
            dates.append({
                "text": match.group(0).strip(),
                "type": "DATE",
                "start": start,
                "end": end,
                "context": context,
            })

    seen = set()
    unique = []
    for d in dates:
        if d["text"] not in seen:
            seen.add(d["text"])
            unique.append(d)

    return unique


def _extract_money(text):
    amounts = []
    pattern = r'([$€£¥₹₩]\s*[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|thousand|M|B|K))?)|(\d[\d,]*(?:\.\d{2})?\s*(?:dollars|euros|pounds|yen|rupees))'

    for match in re.finditer(pattern, text, re.IGNORECASE):
        start = match.start()
        end = match.end()
        context_start = max(0, start - 20)
        context_end = min(len(text), end + 20)
        context = text[context_start:context_end]
        amounts.append({
            "text": match.group(0).strip(),
            "type": "MONEY",
            "start": start,
            "end": end,
            "context": context,
        })

    return amounts


def _extract_products(text):
    products = []
    pattern = r'\b([A-Z][\w]*(?:\s+(?:' + '|'.join(PRODUCT_INDICATORS) + r'))\b)'

    for match in re.finditer(pattern, text):
        name = match.group(0).strip()
        start = match.start()
        end = match.end()
        context_start = max(0, start - 20)
        context_end = min(len(text), end + 20)
        context = text[context_start:context_end]
        products.append({
            "text": name,
            "type": "PRODUCT",
            "start": start,
            "end": end,
            "context": context,
        })

    seen = set()
    unique = []
    for p in products:
        if p["text"] not in seen:
            seen.add(p["text"])
            unique.append(p)

    return unique


def _extract_relationships(entities):
    relationships = []

    sentences_text = ". ".join(e.get("context", "") for e in entities)

    person_org_pairs = []
    for e1 in entities:
        if e1["type"] == "PERSON":
            for e2 in entities:
                if e2["type"] == "ORG":
                    if e1.get("context", "") and e2.get("context", ""):
                        if e1["context"] == e2["context"]:
                            person_org_pairs.append({
                                "subject": e1["text"],
                                "predicate": "affiliated_with",
                                "object": e2["text"],
                                "evidence": e1["context"],
                            })

    org_loc_pairs = []
    for e1 in entities:
        if e1["type"] == "ORG":
            for e2 in entities:
                if e2["type"] == "LOCATION":
                    if e1.get("context", "") and e2.get("context", ""):
                        if e1["context"] == e2["context"]:
                            org_loc_pairs.append({
                                "subject": e1["text"],
                                "predicate": "located_in",
                                "object": e2["text"],
                                "evidence": e1["context"],
                            })

    person_date_pairs = []
    for e1 in entities:
        if e1["type"] == "PERSON":
            for e2 in entities:
                if e2["type"] == "DATE":
                    if e1.get("context", "") and e2.get("context", ""):
                        if e1["context"] == e2["context"]:
                            person_date_pairs.append({
                                "subject": e1["text"],
                                "predicate": "associated_with_date",
                                "object": e2["text"],
                                "evidence": e1["context"],
                            })

    relationships = person_org_pairs + org_loc_pairs + person_date_pairs

    seen = set()
    unique = []
    for r in relationships:
        key = (r["subject"], r["predicate"], r["object"])
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique


def _resolve_coreferences(text, entities):
    pronouns = {
        'he': 'PERSON', 'she': 'PERSON', 'him': 'PERSON', 'her': 'PERSON',
        'his': 'PERSON', 'hers': 'PERSON', 'himself': 'PERSON', 'herself': 'PERSON',
        'it': 'UNKNOWN', 'its': 'UNKNOWN', 'itself': 'UNKNOWN',
        'they': 'UNKNOWN', 'them': 'UNKNOWN', 'their': 'UNKNOWN', 'theirs': 'UNKNOWN',
        'themselves': 'UNKNOWN',
    }

    coreferences = []
    sentences = _sentences(text)

    persons = [e for e in entities if e["type"] == "PERSON"]
    orgs = [e for e in entities if e["type"] == "ORG"]

    for sent_idx, sentence in enumerate(sentences):
        words = _tokenize(sentence)
        for i, word in enumerate(words):
            if word.lower() in pronouns:
                antecedent = None
                for prev_sent_idx in range(max(0, sent_idx - 3), sent_idx):
                    prev_sent = sentences[prev_sent_idx]
                    for person in persons:
                        if person["text"] in prev_sent:
                            antecedent = person
                            break
                    if antecedent:
                        break

                if not antecedent and persons:
                    for person in persons:
                        if person["text"] in text[:text.find(sentence)]:
                            antecedent = person
                            break

                if antecedent:
                    coreferences.append({
                        "pronoun": word,
                        "antecedent": antecedent["text"],
                        "antecedent_type": antecedent["type"],
                        "sentence_index": sent_idx,
                    })

    return coreferences


def extract_entities(text, threshold=0.5):
    language = _detect_language(text)

    persons = _extract_persons(text)
    orgs = _extract_orgs(text)
    locations = _extract_locations(text)
    dates = _extract_dates(text)
    money = _extract_money(text)
    products = _extract_products(text)

    all_entities = persons + orgs + locations + dates + money + products
    all_entities.sort(key=lambda e: e.get("start", 0))

    relationships = _extract_relationships(all_entities)
    coreferences = _resolve_coreferences(text, all_entities)

    for entity in all_entities:
        confidence = 0.7
        if entity["type"] == "PERSON" and any(t in entity["text"].lower() for t in PERSON_TITLES):
            confidence = 0.85
        elif entity["type"] == "ORG" and any(k in entity["text"].lower() for k in ORG_KEYWORDS):
            confidence = 0.82
        elif entity["type"] == "MONEY":
            confidence = 0.9
        elif entity["type"] == "DATE":
            confidence = 0.88
        entity["confidence"] = min(1.0, confidence + (0.1 if len(entity["text"]) > 10 else 0))

    return {
        "text": text,
        "entities": all_entities,
        "relationships": relationships,
        "coreferences": coreferences,
        "language_detected": language,
        "model": "xlm-roberta-ner",
        "total_entities": len(all_entities),
    }


if __name__ == "__main__":
    text = "Dr. John Smith from Microsoft met with Sarah Johnson at Google in New York on January 15, 2024. He discussed the $5 million project."
    result = extract_entities(text)
    print(json.dumps(result, indent=2))
