"""The LLM step: read a 有報 and score the moat, with quotes as evidence.

The model only reads and quotes. It doesn't pick stocks, and every point it
gives has to come with a sentence copied from the filing. evidence.py throws
out any point whose quote isn't really in the text.
"""

from __future__ import annotations

import json
import os

from .yuho import SECTIONS

PROMPT_VERSION = "v1"


class ReadError(RuntimeError):
    """One filing couldn't be read (refusal, cut-off, API error). The run goes on."""

MOAT_TYPES = ["regulation_or_license", "network_effect", "switching_cost", "installed_base",
              "scale_cost", "local_monopoly", "brand", "ip_or_know_how", "other"]
CRITERIA = ["barriers_to_entry", "pricing_power", "runway", "disruption_safety"]

_SCORE = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [0, 1, 2]},
        "reason": {"type": "string", "description": "one or two sentences, in English"},
        "quote": {"type": "string", "description": "verbatim from the text; empty if score is 0"},
    },
    "required": ["score", "reason", "quote"],
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "moats": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": MOAT_TYPES},
                    "claim": {"type": "string", "description": "what the barrier is, in English"},
                    "quote": {"type": "string", "description": "verbatim from the text"},
                    "section": {"type": "string", "enum": list(SECTIONS)},
                },
                "required": ["type", "claim", "quote", "section"],
                "additionalProperties": False,
            },
        },
        "scores": {
            "type": "object",
            "properties": {c: _SCORE for c in CRITERIA},
            "required": CRITERIA,
            "additionalProperties": False,
        },
        "red_flags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "flag": {"type": "string", "description": "in English"},
                    "quote": {"type": "string", "description": "verbatim from the text"},
                },
                "required": ["flag", "quote"],
                "additionalProperties": False,
            },
        },
        "overseas_sales": {
            "type": "object",
            "properties": {
                "stated": {"type": "boolean"},
                "share_pct": {"type": "number", "description": "0 if not stated"},
                "quote": {"type": "string"},
            },
            "required": ["stated", "share_pct", "quote"],
            "additionalProperties": False,
        },
        "thesis": {"type": "string", "description": "the moat case in one sentence, in English"},
    },
    "required": ["moats", "scores", "red_flags", "overseas_sales", "thesis"],
    "additionalProperties": False,
}

SYSTEM = """You are a careful equity analyst applying Chris Hohn's (TCI) rules to a Japanese company.
You get excerpts from its latest 有価証券報告書. Judge ONLY from this text. Ignore anything you may
know about the company from elsewhere, including how it performed after this filing.

Score each criterion 0, 1 or 2:

barriers_to_entry
  2 = the text names a durable barrier a well-funded rival could not copy within ~10 years:
      a licence or regulation, a network effect, high switching costs, a large installed base
      that needs the company's parts or service, a local monopoly, or cost advantages of scale.
  1 = a real advantage, but one that competitors could plausibly copy.
  0 = no barrier shown, or a commodity business that competes on price.
pricing_power
  2 = the text shows the company raising prices or passing cost increases on without losing
      customers, or its product is a small, critical cost for the customer.
  1 = some evidence, partial pass-through.
  0 = price-taker, or the text describes price competition or margins squeezed by costs.
runway
  2 = demand looks structural and growing for 10 to 20 years.
  1 = steady, mature demand.
  0 = shrinking market, or growth that depends on one cycle or one product.
disruption_safety
  2 = no specific, serious risk of substitution, regulatory reversal or loss of a key customer.
  1 = such a risk is named but looks manageable.
  0 = the text names a risk that could break the business model.

Rules for evidence:
- Every score above 0, every moat and every red flag needs a quote copied EXACTLY from the text,
  character for character, 15 to 120 characters long. Do not translate, shorten or join sentences.
- If you cannot find a quote, the score is 0 and the quote is "".
- Ignore boilerplate risks every company lists (earthquakes, pandemics, information security)
  unless the text makes them specific to this business.
- Be strict. Most companies are not moat businesses. A 2 should be rare.
"""


def build_user_message(name: str, code: str, sections: dict[str, str]) -> str:
    parts = [f"Company: {name} ({code[:4]})\n"]
    for key, (_, _, heading) in SECTIONS.items():
        if sections.get(key):
            parts.append(f'<section key="{key}" title="{heading}">\n{sections[key]}\n</section>\n')
    return "\n".join(parts)


class AnthropicReader:
    """Claude via the Messages API, with output_config JSON schema.

    Streams the answer, because the SDK refuses a non-streaming request
    whose max_tokens could take over 10 minutes (the cut-off retry doubles it).
    """

    def __init__(self, model: str, max_tokens: int, client=None):
        if client is None:
            import anthropic  # only needed for real runs

            key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY is empty.")
            client = anthropic.Anthropic(api_key=key)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def _ask(self, name: str, code: str, sections: dict[str, str], tokens: int):
        with self.client.messages.stream(
            model=self.model,
            max_tokens=tokens,
            system=SYSTEM,
            messages=[{"role": "user", "content": build_user_message(name, code, sections)}],
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        ) as stream:
            return stream.get_final_message()

    def read(self, name: str, code: str, sections: dict[str, str]) -> dict:
        """One read. Raises ReadError for a problem with this filing only, so
        the run can go on. Problems with the service (bad key, unknown model,
        rate limit, outage, no network) raise RuntimeError and stop the run."""
        try:
            import anthropic
        except ImportError:  # tests pass a fake client
            anthropic = None
        tokens = self.max_tokens
        for _ in range(2):
            try:
                resp = self._ask(name, code, sections, tokens)
            except Exception as e:
                if anthropic is None:
                    raise
                if isinstance(e, anthropic.APIStatusError) and e.status_code in (400, 413):
                    raise ReadError(f"{code}: HTTP {e.status_code}: {e.message}") from e  # this filing
                if isinstance(e, anthropic.APIStatusError):  # key, model name, rate limit, outage
                    raise RuntimeError(f"{code}: HTTP {e.status_code}: {e.message}. "
                                       f"Reads so far are cached; rerun to continue.") from e
                if isinstance(e, anthropic.APIConnectionError):
                    raise RuntimeError(f"{code}: can't reach the Anthropic API ({e}). "
                                       f"Reads so far are cached; rerun to continue.") from e
                raise
            if resp.stop_reason == "max_tokens":
                tokens *= 2
                continue
            if resp.stop_reason == "refusal":
                details = getattr(resp, "stop_details", None)
                category = getattr(details, "category", None)
                raise ReadError(f"{code}: the model refused" + (f" ({category})" if category else ""))
            text = next((b.text for b in resp.content if b.type == "text"), None)
            if text is None:
                raise ReadError(f"{code}: no text in the answer")
            try:
                return json.loads(text)
            except json.JSONDecodeError as e:
                raise ReadError(f"{code}: answer isn't valid JSON ({e})") from e
        raise ReadError(f"{code}: answer still cut off at {tokens // 2} tokens")


class FakeReader:
    """For tests and the demo: answers come from a function (code, run) -> dict."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[tuple[str, int]] = []
        self._run: dict[str, int] = {}

    def read(self, name: str, code: str, sections: dict[str, str]) -> dict:
        run = self._run.get(code, 0) + 1
        self._run[code] = run
        self.calls.append((code, run))
        return self.answer(code, run)
