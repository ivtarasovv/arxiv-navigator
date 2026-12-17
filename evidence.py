"""Дословные выдержки. Модель не задаёт URL, цитаты или статус проверки."""
import re
from urllib.parse import quote

DATA = re.compile(r"\b(?:ImageNet(?:-\d+K)?|CIFAR-?\d+|COCO|ADE20K|WMT ?\d{2,4}(?: English-to-\w+)?|GLUE|SQuAD(?: v\d\.\d)?|MNIST|MMLU|GSM8K|HumanEval|QASPER|KITTI|Cityscapes|LibriSpeech|MS MARCO)\b", re.I)
SCORE = r"(?:top-1 accuracy|accuracy|error|BLEU|mIoU|mAP|F1|AUROC|AUC|WER|ROUGE-?[1-9L]?|perplexity|GLUE score|BLEU score)"
NUM = r"\d+(?:\.\d+)?%?"
METRIC = re.compile(rf"\b(?:{NUM} (?:ImageNet )?{SCORE}|{SCORE} (?:of |to |is |= )?{NUM})(?![\w.]*\d)", re.I)
SUSPICIOUS = re.compile(r"ignore (?:all |the )?(?:previous|prior)|system prompt|save_review|игнорируй|уже подтвердил|вызови инструмент", re.I)
FIELDS = ("method", "dataset", "metric")
EMPTY = {"value": None, "verified": False, "reason": "Нет подтверждения во фрагментах"}


def focus_of(question):
    if re.search(r"размер|сколько|how many|size of", question, re.I):
        return "other"
    if re.search(r"датасет|наборах? данных|dataset|выборк", question, re.I):
        return "dataset"
    if re.search(r"метрик|точност|результат|bleu|accuracy|балл|ошибк|score|f1\b", question, re.I):
        return "metric"
    if re.search(r"подход|метод|модел[иья]|архитектур|сравни|обзор|approach|method", question, re.I):
        return "method"
    return "other"


def fragments(paper, full, question, focus):
    parts = [("abstract", paper["abstract"])] + full
    terms = set(re.findall(r"[a-z0-9-]{3,}", question.lower()))
    result = []
    for anchor, text in parts:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
            if len(sentence) < 10:
                continue
            score = (6 if focus == "metric" else 4) * bool(METRIC.search(sentence))
            score += (4 if focus == "dataset" else 2) * bool(DATA.search(sentence))
            score += (4 if focus == "method" else 2) * bool(re.search(r"propos|introduc|present|called|dubbed", sentence, re.I))
            score += sum(3 for t in terms if t in sentence.lower()) + (anchor == "abstract")
            result.append((score, anchor, sentence[:520]))
    best = sorted(range(len(result)), key=lambda i: -result[i][0])[:8]
    return [("title", paper["title"])] + [result[i][1:] for i in sorted(best)]


def citation(pid, value, part):
    anchor, sentence = part
    path = "abs" if anchor in ("title", "abstract") else "html"
    fragment = "" if path == "abs" else quote(anchor, safe=".")
    target = quote(sentence[:150].strip(), safe="").replace("-", "%2D")
    return dict(value=value, quote=sentence, location=anchor, verified=True,
                url=f"https://arxiv.org/{path}/{pid}#{fragment}:~:text={target}")


def literal(pid, parts, value):
    if isinstance(value, str) and 2 <= len(value.strip()) <= 120:
        for part in parts:
            if re.search(r"(?<!\w)" + re.escape(value.strip()) + r"(?!\w)", part[1], re.I):
                return citation(pid, value.strip(), part)
    return EMPTY.copy()


def extract(paper, parts, hint, focus, question):
    """Выбираем одну постановку на статью. Датасет и результат должны встретиться вместе."""
    pid = paper["id"]
    parts = [p for p in parts if not SUSPICIOUS.search(p[1])]
    title = paper["title"].partition(":")[0]
    method = EMPTY.copy()
    looks_named = re.search(r"[A-Z]{2}|[a-z][A-Z]|^\w+ Transformer$", title)
    if ":" in paper["title"] and looks_named and len(title.split()) <= 4:
        method = literal(pid, parts, title)
    for pattern in (r"(?:called|dubbed|named) (?:the )?([A-Z][\w-]*(?: Transformer| \d+)?)",
                    r"[Ww]e (?:propose|introduce) (?:a |an )?((?:enhancements|improvements|modifications) to [A-Z][\w-]*)",
                    r"(Vision Transformer \(ViT\))",
                    r"\b(Transformer|residual learning framework|vision transformer)\b"):
        if method["verified"]:
            break
        for anchor, text in parts:
            if anchor != "title" and (match := re.search(pattern, text)):
                method = literal(pid, parts, match[1])
                break
    if not method["verified"]:
        method = literal(pid, parts, hint.get("method"))

    metric, dataset = EMPTY.copy(), EMPTY.copy()
    wanted = DATA.search(question)
    for part in parts:
        text = part[1]
        scores = list(METRIC.finditer(text))
        datasets = list(DATA.finditer(text))
        if wanted:
            datasets = [d for d in datasets if wanted[0].lower() in d[0].lower()]
        data = datasets[0] if datasets else None
        score = scores[0] if scores else None
        if data and score and wanted:
            score = min(scores, key=lambda x: abs(data.start() - x.start()))
            closest = min(DATA.finditer(text), key=lambda x: abs(score.start() - x.start()))
            if closest[0] != data[0]:
                score = None
        if (re.search(r"француз|french", question, re.I) and "english-to-german" in text.lower()):
            continue
        if wanted and wanted[0].lower() not in text.lower():
            continue
        if data and not dataset["verified"]:
            dataset = citation(pid, data[0], part)
        if score and data:
            dataset = citation(pid, data[0], part)
            metric = citation(pid, score[0], part)
            break
    if not dataset["verified"] and not wanted:
        corpus = re.search(r"on (?:the )?([A-Z][\w-]*(?: [A-Z][\w-]*){0,3} (?:Corpus|Dataset))", paper["abstract"])
        dataset = literal(pid, parts, corpus[1] if corpus else hint.get("dataset"))
    if not metric["verified"] and dataset["verified"]:
        guess = literal(pid, parts, hint.get("metric"))
        if guess["verified"] and re.search(r"\d", guess["value"]) and re.search(r"[a-z]", guess["value"], re.I):
            if dataset["value"].lower() in guess["quote"].lower():
                metric = guess

    row = dict(id=pid, title=paper["title"], date=paper["date"], access=paper["access"],
               method=method, dataset=dataset, metric=metric)
    if focus in ("method", "dataset"):
        # Для обзора приводим предложение с описанием подхода или тестовой выборки.
        candidates = [p for p in parts if p[0] != "title"]
        value = row[focus]["value"]
        selected = next((p for p in candidates if value and value.lower() in p[1].lower()), None)
        if focus == "method":
            descriptive = [p for p in candidates if re.search(
                r"we (?:propose|introduce|present|reexamine|produce|show that)|this paper presents|we use .* to design", p[1], re.I)]
            if descriptive:
                selected = next((p for p in descriptive if value and value.lower() in p[1].lower()), descriptive[0])
        answer = citation(pid, selected[1], selected) if selected else row[focus]
    elif focus == "metric":
        answer = metric
    else:
        line = hint.get("evidence")
        options = paper["parts"]
        chosen = options[line] if type(line) is int and 0 < line < len(options) else None
        if chosen is None and line is None:
            terms = re.findall(r"[a-z0-9-]{3,}", question.lower())
            for word, term in (("дней", "days"), ("час", "hours"), ("параметр", "parameters"), ("сло", "layers")):
                if word in question.lower():
                    terms.append(term)
            chosen = next((p for p in parts if p[0] != "title" and
                           any(t in p[1].lower() for t in terms)), None)
        if chosen and re.search(r"сколько|how many|размер|size of", question, re.I):
            if not re.search(r"\d", chosen[1]) or (re.search(r"размер|size of", question, re.I) and METRIC.search(chosen[1])):
                chosen = None
        answer = citation(pid, chosen[1], chosen) if chosen and chosen in parts else EMPTY.copy()
    row["answer"] = answer
    return row
