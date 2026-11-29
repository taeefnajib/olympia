"""LLM nodes' shared logic, copied verbatim into exported scripts (``core/export_helpers.py``), so a script calls
the model and reads its answers exactly as Olympia does. Keep the functions self-contained: standard imports only,
inside the body.

``_olympia_llm_caller`` is a minimal client for the two wire protocols (Anthropic's Messages API and the
OpenAI-compatible chat API); ``olympia.llm.client`` is the richer one used by Settings and Oly.
"""
from __future__ import annotations


def _olympia_llm_caller(protocol, base_url, api_key, model, temperature=0.0, max_tokens=512,
                        max_tokens_param="max_tokens", timeout=120.0, retries=3, seed=None):
    """A function ``call(system, user, seed=None) -> (text, input_tokens, output_tokens)`` for one model. ``seed``
    (per call, else the caller's) is sent to OpenAI-compatible APIs only; give it only to providers that take one.
    Rate limits, server errors and timeouts are retried with backoff; other errors raise RuntimeError."""
    import time

    import httpx
    url = base_url.rstrip("/") + ("/messages" if protocol == "anthropic" else "/chat/completions")
    headers = {"content-type": "application/json"}
    if protocol == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if api_key:
            headers["x-api-key"] = api_key
    elif api_key:
        headers["authorization"] = f"Bearer {api_key}"

    def call(system, user, seed=seed):
        if protocol == "anthropic":
            body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": user}], "temperature": temperature}
            if system:
                body["system"] = system
        else:
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
            body = {"model": model, "messages": messages, max_tokens_param: max_tokens, "temperature": temperature}
            if seed is not None:
                body["seed"] = int(seed)
        for attempt in range(retries + 1):
            try:
                resp = httpx.post(url, headers=headers, json=body, timeout=timeout)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt == retries:
                    raise RuntimeError(f"Couldn't reach the model at {url}: {exc}") from exc
                time.sleep(min(30.0, 2.0 * 2 ** attempt))
                continue
            if resp.status_code in (408, 409, 425, 429, 500, 502, 503, 504, 529) and attempt < retries:
                time.sleep(min(30.0, 2.0 * 2 ** attempt))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"The model returned {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            if protocol == "anthropic":
                text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
                usage = data.get("usage") or {}
                return text, usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
            choices = data.get("choices") or [{}]
            content = (choices[0].get("message") or {}).get("content") or ""
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            usage = data.get("usage") or {}
            return str(content), usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
        raise RuntimeError("unreachable")

    return call


def _olympia_llm_fields(spec):
    """Parse ``"sentiment: positive|negative|neutral, score: number, summary"`` into
    ``[(name, type, options)]``: types text (the default), number, integer, boolean, or a list of options."""
    import re
    fields = []
    for part in [p.strip() for p in (spec or "").split(",") if p.strip()]:
        name, _, kind = part.partition(":")
        name, kind = name.strip(), kind.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Field names are letters, digits and underscores ({name!r} isn't)")
        if "|" in kind:
            fields.append((name, "options", [o.strip() for o in kind.split("|") if o.strip()]))
        elif kind.lower() in ("", "text", "string", "str"):
            fields.append((name, "text", None))
        elif kind.lower() in ("number", "float"):
            fields.append((name, "number", None))
        elif kind.lower() in ("integer", "int"):
            fields.append((name, "integer", None))
        elif kind.lower() in ("boolean", "bool"):
            fields.append((name, "boolean", None))
        else:
            raise ValueError(f"Unknown type {kind!r} for {name!r}: use text, number, integer, boolean or a|b|c")
    if len({f[0] for f in fields}) != len(fields):
        raise ValueError("Field names must be different")
    return fields


def _olympia_llm_render(template, row):
    """The prompt with ``{column}`` replaced by the row's value (``{{`` and ``}}`` are literal braces)."""
    import math
    import re

    def value(match):
        key = match.group(1).strip()
        if key not in row:
            raise ValueError(f"The prompt uses {{{key}}}, which isn't a column; columns: {list(row)[:20]}")
        v = row[key]
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)

    text = template.replace("{{", "\x00").replace("}}", "\x01")
    return re.sub(r"\{([^{}\x00\x01]+)\}", value, text).replace("\x00", "{").replace("\x01", "}")


def _olympia_llm_parse(text, fields):
    """Read the model's JSON answer into ``{field: value}``; raise ValueError when it doesn't fit the fields."""
    import json
    import re
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("the answer has no JSON object")
    try:
        data = json.loads(match.group(0))
    except ValueError as exc:
        raise ValueError(f"the answer isn't valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError("the answer isn't a JSON object")  # noqa: TRY004  (callers retry on ValueError: a bad answer)
    out = {}
    for name, kind, options in fields:
        v = data.get(name)
        if v is None:
            raise ValueError(f"the answer has no {name!r}")
        if kind == "number":
            v = float(v)
        elif kind == "integer":
            v = round(float(v))
        elif kind == "boolean":
            v = v if isinstance(v, bool) else str(v).strip().lower() in ("true", "yes", "1")
        elif kind == "options":
            match_option = next((o for o in options if o.lower() == str(v).strip().lower()), None)
            if match_option is None:
                raise ValueError(f"{name!r} is {v!r}, not one of {options}")
            v = match_option
        else:
            v = str(v)
        out[name] = v
    return out


def _olympia_llm_transform(df, call, prompt, output="text", column="llm_output", fields="", system="",
                           concurrency=4, on_error="empty", on_progress=None):
    """Run ``prompt`` (with ``{column}`` placeholders) for every row of ``df`` through ``call`` and return
    ``(df with the answers as new columns, stats)``. ``output="text"`` adds one column; ``"fields"`` asks for a
    JSON object with the declared fields (``_olympia_llm_fields``) and adds one column per field. A row whose
    answer doesn't fit is asked once more; then it's left empty (``on_error="empty"``) or fails the run."""
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd
    spec = _olympia_llm_fields(fields) if output == "fields" else []
    if output == "fields" and not spec:
        raise ValueError("Declare at least one field, e.g. sentiment: positive|negative, score: number")
    names = [f[0] for f in spec] if spec else [column]
    clash = [n for n in names if n in df.columns]
    if clash:
        raise ValueError(f"The data already has columns named {clash}; choose other output names")
    instructions = system
    if spec:
        kinds = {"text": "a string", "number": "a number", "integer": "a whole number", "boolean": "true or false"}
        described = "; ".join(f'"{n}": ' + (" or ".join(f'"{o}"' for o in opts) if k == "options" else kinds[k]) for n, k, opts in spec)
        instructions = ((system + "\n\n") if system else "") + (
            "Answer with only a JSON object, no other text, with exactly these keys: " + described + ".")
    records = df.to_dict("records")
    prompts = [_olympia_llm_render(prompt, r) for r in records]

    def one(i):
        text, tin, tout = call(instructions, prompts[i])
        if not spec:
            return {column: text.strip()}, tin, tout, None
        try:
            return _olympia_llm_parse(text, spec), tin, tout, None
        except ValueError as first:
            retry = prompts[i] + f"\n\nYour previous answer was rejected ({first}). Answer again with only the JSON object."
            text, tin2, tout2 = call(instructions, retry)
            try:
                return _olympia_llm_parse(text, spec), tin + tin2, tout + tout2, None
            except ValueError as second:
                if on_error != "empty":
                    raise ValueError(f"Row {i + 1}: {second}") from second
                return {n: None for n in names}, tin + tin2, tout + tout2, str(second)

    results = [None] * len(records)
    stats = {"rows": len(records), "failed": 0, "input_tokens": 0, "output_tokens": 0}
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futures = {pool.submit(one, i): i for i in range(len(records))}
        done = 0
        try:
            for future, i in futures.items():
                values, tin, tout, err = future.result()
                results[i] = values
                stats["input_tokens"] += int(tin or 0)
                stats["output_tokens"] += int(tout or 0)
                if err:
                    stats["failed"] += 1
                    errors.append(f"row {i + 1}: {err}")
                done += 1
                if on_progress is not None and on_progress(done, len(records)) is False:
                    raise RuntimeError(f"Stopped after {done} of {len(records)} rows: the run was cancelled")
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    answers = pd.DataFrame(results, columns=names, index=df.index)
    stats["errors"] = errors[:20]
    return pd.concat([df, answers], axis=1), stats


def _olympia_llm_rows(text, fields):
    """Read a JSON array of rows from the model's answer: ``(valid rows, number rejected)``. Each row must fit
    the fields (``_olympia_llm_parse`` rules); rows that don't are dropped, not repaired."""
    import json
    import re
    match = re.search(r"\[.*\]", text or "", re.DOTALL)
    if not match:
        return [], 0
    try:
        items = json.loads(match.group(0))
    except ValueError:
        return [], 0
    rows, rejected = [], 0
    for item in items if isinstance(items, list) else []:
        try:
            rows.append(_olympia_llm_parse(json.dumps(item), fields))
        except (ValueError, TypeError):
            rejected += 1
    return rows, rejected


def _olympia_llm_synthesize(call, description, columns, rows=100, batch_size=25, concurrency=4, unique=True,
                            max_rounds=6, on_progress=None, seed=None):
    """Generate a table of ``rows`` rows described by ``description`` with the typed ``columns``
    (``_olympia_llm_fields`` syntax) through ``call``. Rows are asked for in batches (in parallel), checked
    against the column types, de-duplicated when ``unique``, and topped up for at most ``max_rounds`` rounds.
    Returns ``(DataFrame, stats)``; batches are combined in batch order, so the result doesn't depend on timing.
    With ``seed``, batch n is asked with seed + n (for providers that take a seed)."""
    import math
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd
    spec = _olympia_llm_fields(columns)
    if not spec:
        raise ValueError("Declare the columns, e.g. name: text, age: integer, plan: free|pro, spend: number")
    names = [f[0] for f in spec]
    kinds = {"text": "a string", "number": "a number", "integer": "a whole number", "boolean": "true or false"}
    described = "; ".join(f'"{n}": ' + (" or ".join(f'"{o}"' for o in opts) if k == "options" else kinds[k]) for n, k, opts in spec)
    system = ("You generate realistic, varied synthetic data. Answer with only a JSON array of objects, no other text. "
              f"Every object has exactly these keys: {described}.")
    collected, seen = [], set()
    stats = {"rows": 0, "requests": 0, "rejected": 0, "duplicates": 0, "input_tokens": 0, "output_tokens": 0}
    batch_no, stalls = 0, 0
    for _ in range(int(max_rounds)):
        missing = int(rows) - len(collected)
        if missing <= 0:
            break
        sizes = [min(int(batch_size), missing - i * int(batch_size)) for i in range(math.ceil(missing / int(batch_size)))]
        prompts = []
        for size in sizes:
            batch_no += 1
            text = (f"{description.strip()}\n\nWrite {size} rows (batch {batch_no}). Make every row different "
                    "from the others and from typical examples; vary the values across their whole range.")
            prompts.append((text, None if seed is None else int(seed) + batch_no))
        with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            answers = list(pool.map(lambda p: call(system, p[0], seed=p[1]), prompts))  # in batch order
        before = len(collected)
        for text, tin, tout in answers:
            stats["requests"] += 1
            stats["input_tokens"] += int(tin or 0)
            stats["output_tokens"] += int(tout or 0)
            got, rejected = _olympia_llm_rows(text, spec)
            stats["rejected"] += rejected
            for row in got:
                key = tuple(row[n] for n in names)
                if unique and key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)
                if len(collected) < int(rows):
                    collected.append(row)
        if on_progress is not None and on_progress(len(collected), int(rows)) is False:
            raise RuntimeError(f"Stopped with {len(collected)} of {rows} rows: the run was cancelled")
        stalls = stalls + 1 if len(collected) == before else 0
        if stalls >= 2:  # two rounds in a row added nothing: the model can't do better
            break
    stats["rows"] = len(collected)
    return pd.DataFrame(collected, columns=names), stats
