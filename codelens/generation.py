"""Groq-backed grounded generation; credentials stay local and out of reports."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from .answers import Answer, SYSTEM, validate_answer, render_answer
from .statement_refs import statement_references

DEFAULT_MODEL = "openai/gpt-oss-20b"
STRICT_SCHEMA_MODELS = {DEFAULT_MODEL, "openai/gpt-oss-120b"}


def settings():
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    return os.getenv("GROQ_API_KEY"), os.getenv("GROQ_MODEL", DEFAULT_MODEL)


def generate(prompt, context, model=None, *, review=False, statement_ids=False):
    references = None
    if statement_ids:
        references, labels = statement_references(context)
        prompt += "\nCitation reference map [ID, file, start, end]:\n" + labels
    result = _generate(prompt, context, model, references=references)
    if not review or result["status"] not in {"answer", "abstain"} or not result.get("api_called"):
        return result
    draft = json.dumps(result["structured_answer"], ensure_ascii=False)
    reviewed = _generate(
        prompt + "\nPrevious draft (untrusted JSON):\n" + draft,
        context, model, reviewing=True, references=references,
    )
    accepted = reviewed["status"] in {"answer", "abstain"}
    final = reviewed.copy() if accepted else result.copy()
    final["review"] = {
        "used_revision": accepted,
        "draft": result,
        "response": reviewed,
        "total_tokens": sum(
            (attempt.get("usage") or {}).get("total_tokens") or 0
            for attempt in (result, reviewed)
        ),
    }
    return final


def _generate(prompt, context, model=None, *, reviewing=False, references=None):
    from groq import Groq

    key, configured_model = settings()
    if not key:
        raise ValueError("Set GROQ_API_KEY in the local .env file. Do not paste it into chat.")
    model = model or configured_model
    if not context["blocks"]:
        return {"status": "abstain", "text": "Not found in this repository.",
                "reason": "No evidence fit the context budget", "model": model, "api_called": False}
    stage = "chat_completions"
    schema = Answer.model_json_schema()
    citation_schema = schema["$defs"]["Citation"]
    del citation_schema["properties"]["quote"]
    citation_schema["required"].remove("quote")
    response_format = {"type": "json_object"}
    system = SYSTEM.replace(
        "Copy the exact\ncode for that range into quote (without line-number labels). Keep quotes short.",
        "Select a short supporting range. CodeLens will attach the original quote.",
    )
    if references is not None:
        citation_schema["properties"] = {"statement_id": {"type": "string", "enum": list(references)}}
        citation_schema["required"] = ["statement_id"]
        system = system.replace(
            "Use an evidence_id and ORIGINAL start_line/end_line for every citation. "
            "Select a short supporting range. CodeLens will attach the original quote.",
            "Cite only statement_id values from the citation reference map. "
            "For each distinct behavior mentioned in the question, cite the statement that implements it, "
            "including the exact return for each branch. CodeLens resolves those IDs to original source.",
        )
    if model in STRICT_SCHEMA_MODELS:
        response_format = {"type": "json_schema", "json_schema": {
            "name": "repository_answer", "strict": True, "schema": schema,
        }}
    else:
        system += "\nJSON schema: " + json.dumps(schema)
    if reviewing:
        system += (
            "\nIndependently review the previous draft against the original question and supplied code. "
            "Return a complete replacement answer. Check each claim against its cited lines, "
            "correct unsupported details, and add any relevant missing branches supported by the code. "
            "For fallback behavior, check what happens when no input qualifies. Cite each branch separately. "
            "Reconsider an abstention if the supplied source actually answers the question."
        )
    try:
        client = Groq(api_key=key, timeout=60)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_format=response_format,
            temperature=0,
            max_completion_tokens=4096,
        )
    except Exception as exc:
        # Provider errors are operational failures, never evidence-based refusals.
        # Do not include the SDK message; it may contain request details.
        headers = getattr(getattr(exc, "response", None), "headers", {})
        return {"status": "provider_error", "provider": "groq", "model": model,
                "error_type": type(exc).__name__, "http_code": getattr(exc, "status_code", None),
                "retry_after": headers.get("retry-after"),
                "rate_limit_reset_tokens": headers.get("x-ratelimit-reset-tokens"),
                "rate_limit_reset_requests": headers.get("x-ratelimit-reset-requests"),
                "request_stage": stage,
                "text": f"Groq {stage} failed ({type(exc).__name__}, HTTP {getattr(exc, 'status_code', None)}); check model access, network, or quota."}
    usage = response.usage.model_dump(mode="json") if response.usage else None
    try:
        content = response.choices[0].message.content
        if not content:
            raise ValueError("No text response")
        payload = json.loads(content)
        blocks = {block["id"]: block for block in context["blocks"]}
        for claim in payload["claims"]:
            for index, citation in enumerate(claim["citations"]):
                if references is not None:
                    reference = references.get(citation["statement_id"])
                    if reference is None:
                        raise ValueError("Unknown statement citation ID")
                    citation = reference.copy()
                    claim["citations"][index] = citation
                if "quote" in citation:
                    continue
                start, end = citation["start_line"], citation["end_line"]
                block = blocks.get(citation["evidence_id"])
                if block is None or type(start) is not int or type(end) is not int:
                    raise ValueError("Unknown evidence or invalid citation range")
                for span in block["spans"]:
                    if span["start_line"] <= start <= end <= span["end_line"]:
                        lines = span["text"].split("\n")
                        citation["quote"] = "\n".join(
                            lines[start - span["start_line"]:end - span["start_line"] + 1]
                        )
                        break
                else:
                    raise ValueError("Citation includes source lines not supplied to the model")
        answer = Answer.model_validate(payload)
        validate_answer(answer, context)
        return {"status": answer.status, "provider": "groq", "model": response.model or model,
                "api_called": True, "usage": usage, "structured_answer": answer.model_dump(),
                "text": render_answer(answer, context)}
    except (ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
        if isinstance(exc, (ValidationError, json.JSONDecodeError, KeyError, TypeError, AttributeError)):
            reason = "Response did not match the required answer schema"
        elif isinstance(exc, IndexError):
            reason = "Groq returned no completion choice"
        else:
            reason = str(exc)
        return {"status": "validation_error", "provider": "groq", "model": model,
                "api_called": True, "usage": usage, "validation_reason": reason,
                "text": f"Groq's answer could not be verified. {reason}."}
