"""Hand-written agent loop over the OpenAI Responses API: reason -> call tools -> observe -> repeat."""

import json
import time
from dataclasses import dataclass, field
from typing import Any

import structlog
from openai import AsyncOpenAI

from app.agent.prompts import AGENT_SYSTEM_PROMPT
from app.agent.tools import TOOLS, ToolExecutor
from app.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    output: dict[str, Any]
    duration_ms: float


@dataclass
class AgentStep:
    number: int
    reasoning: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class AgentRun:
    model: str
    reasoning_effort: str
    steps: list[AgentStep]
    final_answer: str | None
    # Last successful calculate_estimate output: the numbers come from the tool, not from the LLM
    estimate: dict[str, Any] | None
    stop_reason: str  # "completed" | "max_iterations"
    usage: dict[str, int]
    duration_ms: float


def _add_usage(totals: dict[str, int], usage: Any) -> None:
    if usage is None:
        return
    totals["input_tokens"] += usage.input_tokens
    totals["output_tokens"] += usage.output_tokens
    totals["reasoning_tokens"] += usage.output_tokens_details.reasoning_tokens


async def run_agent(
    transcript: str,
    executor: ToolExecutor,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_iterations: int | None = None,
    client: AsyncOpenAI | None = None,
) -> AgentRun:
    settings = get_settings()
    model = model or settings.AGENT_MODEL
    reasoning_effort = reasoning_effort or settings.AGENT_REASONING_EFFORT
    max_iterations = max_iterations or settings.AGENT_MAX_ITERATIONS
    client = client or AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    steps: list[AgentStep] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    estimate: dict[str, Any] | None = None
    previous_response_id: str | None = None
    # First turn sends the transcript; every later turn sends only the tool outputs, and
    # previous_response_id makes the API replay the rest of the conversation (incl. reasoning)
    next_input: str | list[dict[str, Any]] = transcript
    started = time.perf_counter()

    def finish(final_answer: str | None, stop_reason: str) -> AgentRun:
        run = AgentRun(
            model=model,
            reasoning_effort=reasoning_effort,
            steps=steps,
            final_answer=final_answer,
            estimate=estimate,
            stop_reason=stop_reason,
            usage=usage,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        logger.info("agent_finished", steps=len(steps), stop_reason=stop_reason, duration_ms=run.duration_ms, **usage)
        return run

    for number in range(1, max_iterations + 1):
        response = await client.responses.create(
            model=model,
            # instructions are NOT carried over by previous_response_id: send them every turn
            instructions=AGENT_SYSTEM_PROMPT,
            input=next_input,
            tools=TOOLS,
            reasoning={"effort": reasoning_effort, "summary": "auto"},
            previous_response_id=previous_response_id,
        )
        _add_usage(usage, response.usage)
        step = AgentStep(number=number)
        steps.append(step)

        calls = []
        for item in response.output:
            if item.type == "reasoning":
                step.reasoning.extend(part.text for part in item.summary)
            elif item.type == "function_call":
                calls.append(item)

        # Natural exit: the model answered without asking for any tool
        if not calls:
            return finish(response.output_text, "completed")

        outputs: list[dict[str, Any]] = []
        for call in calls:
            began = time.perf_counter()
            try:
                arguments = json.loads(call.arguments)
            except json.JSONDecodeError as exc:
                arguments, output = {}, {"error": f"invalid JSON arguments: {exc}"}
            else:
                output = await executor.execute(call.name, arguments)
            duration_ms = round((time.perf_counter() - began) * 1000, 1)
            step.tool_calls.append(ToolCall(call.call_id, call.name, arguments, output, duration_ms))
            logger.info("agent_tool_call", step=number, tool=call.name, duration_ms=duration_ms)

            if call.name == "calculate_estimate" and "error" not in output:
                estimate = output
            # Same call_id as the request: that's how the API pairs each output with its call
            outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(output)})

        previous_response_id = response.id
        next_input = outputs

    # Safety stop: the model kept calling tools past the limit
    return finish(None, "max_iterations")


def _describe_observation(call: ToolCall) -> list[str]:
    if "error" in call.output:
        return [f"ERROR: {call.output['error']}"]
    if call.name == "search_budgets":
        if not call.output["items"]:
            return ["no results"]
        return [
            f"[{item['relevance']} {item['relevance_score']:.2f}] id={item['id']} {item['budget_id']} "
            f"{item['estimated_hours']}h  {item['component']}"
            for item in call.output["items"]
        ]
    if call.name == "calculate_estimate":
        lines = [
            f"{component['name']}: {component['estimated_hours']}h "
            f"(median {component['reference_median_hours']}h of {component['reference_count']} refs"
            f"{', UNBUDGETED' if component['unbudgeted'] else ''})"
            for component in call.output["components"]
        ]
        
        warnings = [f"WARNING: {warning}" for warning in call.output.get("warnings", [])]
        return [*lines, f"TOTAL: {call.output['total_hours']}h", *warnings]
    return [json.dumps(call.output)[:300]]


def format_trace(run: AgentRun) -> str:
    lines = [f"=== AGENT RUN model={run.model} reasoning_effort={run.reasoning_effort} ==="]
    for step in run.steps:
        lines.append(f"\n--- STEP {step.number} ---")
        for summary in step.reasoning:
            lines.append(f"REASONING: {summary}")
        for call in step.tool_calls:
            lines.append(f"ACTION: {call.name}({json.dumps(call.arguments, ensure_ascii=False)})  [{call.duration_ms} ms]")
            lines.extend(f"  OBSERVATION: {line}" for line in _describe_observation(call))
        if not step.tool_calls:
            lines.append("ACTION: none -> final answer")
    lines.append("\n=== FINAL ANSWER ===")
    lines.append(run.final_answer or f"(no final answer: stopped by {run.stop_reason})")
    lines.append(
        f"\n=== STATS === steps={len(run.steps)} stop_reason={run.stop_reason} duration_ms={run.duration_ms} "
        f"input_tokens={run.usage['input_tokens']} output_tokens={run.usage['output_tokens']} "
        f"reasoning_tokens={run.usage['reasoning_tokens']}"
    )
    return "\n".join(lines)