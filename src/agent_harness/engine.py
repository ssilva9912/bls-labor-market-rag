"""The agent: (rewrite follow-up) -> research -> write -> review -> one revision.

Research is the only step where the model chooses actions. Writing sees only the evidence the
tools returned. Review is deterministic code (review.py). A draft that fails goes back to
research once (e.g. for a missing calculation) and is rewritten; if it still fails it is
returned marked unverified, with the problems listed, never silently.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import time
from dataclasses import asdict, dataclass, field

from agent_harness import guard as guarding
from agent_harness import helpers, outbound
from agent_harness import llm as llm_module
from agent_harness.llm import Ollama, Settings, text_tool_calls
from agent_harness.profile import Profile
from agent_harness.review import cited_ids, fixable, review
from agent_harness.tools import Evidence, SearchTool, Tool, Toolbox

MAX_TURNS = 6        # research turns (each may contain several tool calls)
MAX_TOOL_CALLS = 10
RETRY_TURNS = 2      # research turns after a failed review


@dataclass
class Result:
    question: str
    answer: str
    status: str                      # verified | unverified | abstained | blocked | failed
    issues: list[str]
    evidence: list[dict]
    trace: list[dict]
    model: str
    seconds: float
    model_calls: int
    tool_calls: int
    output_tokens: int
    draft: str = ''
    revised: bool = False
    error: str | None = None
    sources: list[str] = field(default_factory=list)
    standalone_question: str = ''    # the question after follow-up rewriting, when it changed
    memories: list[str] = field(default_factory=list)
    helper_model: str | None = None
    helper_calls: int = 0
    guard: list[dict] = field(default_factory=list)   # every guard check: question and each tool result
    guard_version: str = ''
    outbound: list[dict] = field(default_factory=list)  # every call to an outside server: sent, blocked or declined
    prompt_tokens: int = 0
    reliability: list[dict] = field(default_factory=list)  # retries, open circuits, fallbacks (llm.py)
    served_by: dict = field(default_factory=dict)          # model -> calls it answered, main and helper


def research_prompt(profile: Profile, tools: list[Tool], memories: list[str]) -> str:
    lines = [f'You are the research step of {profile.role}. Gather the evidence needed to answer the user\'s '
             'question by calling tools. You do not write the final answer.', '']
    context = profile.context()
    if context:
        lines += [context, '']
    lines += ['Tools:'] + [f'- {t.guidance}' for t in tools] + ['', 'Rules:',
              '- Every figure must come from a tool result. Never state numbers from memory.']
    lines += [f'- {rule}' for rule in profile.research_rules]
    lines += ['- When you have everything needed, stop calling tools and reply with the single word DONE.',
              '- If the tools cannot answer the question, reply DONE without guessing.']
    if memories:
        lines += ['', 'The user asked you to remember these facts about them; use them to interpret the question '
                  '(for example "my state" or "our pay"):'] + [f'- {m}' for m in memories]
    return '\n'.join(lines)


def write_prompt(profile: Profile) -> str:
    rules = ['Answer in one to four sentences.',
             'Cite the evidence id after each sentence that states a figure, e.g. [Q1] or [Q1][C2].',
             'Copy figures exactly as they appear in the evidence. Use a calculator result [C#] for any difference, '
             'ratio or percentage.', *profile.write_rules,
             'State a difference as a positive amount and say which is higher or lower.',
             'Each SQL result answers the query shown with it, and its note says how the rows were chosen: a query '
             'sorted highest first with LIMIT 1 returns the single highest row. If any evidence item holds the figures '
             'asked for, answer.',
             f'Only if no evidence item answers the question, reply exactly: "{profile.review.abstention}"',
             'Cite only ids that appear in the evidence. Never invent an id such as [C1] for arithmetic you did '
             'yourself.',
             'Do not add a sources list; it is added for you, and do not add notes about how you wrote the answer.']
    return (f'You are the writing step of {profile.role}. Answer the question using ONLY the evidence provided. '
            'Rules:\n' + '\n'.join(f'- {r}' for r in rules))


def evidence_block(evidence: list[Evidence], profile: Profile) -> str:
    notes = {c.name: c.note for c in profile.review.caveats}
    parts = [f'[{e.id}] {e.label or e.tool}\n{e.text}' + ''.join(f'\n({notes[c]})' for c in e.caveats if c in notes)
             for e in evidence]
    return '\n\n'.join(parts) or '(no evidence was found)'


class Agent:
    """One configured agent: a profile, a main model, an optional small helper model and extra tools."""

    def __init__(self, profile: Profile, model: str | None = None, helper_model: str | None = None,
                 extra_tools: list[Tool] | None = None, search_helper: bool = False, settings: Settings | None = None,
                 rewrite_followups: bool = True, helper_num_gpu: int | None = 0, use_guard: bool = True,
                 llm=None, outbound_rule: bool = True, approve=None, transport=None):
        self.profile = profile
        self.guard = profile.guard() if (use_guard and profile.guard) else None
        self.guard_log = profile.guard_log if self.guard else None
        self.rewrite_followups = rewrite_followups
        # The helper runs on the CPU by default: on an 8 GB GPU, alternating two models makes Ollama swap them
        # in and out of video memory on every call (and on one laptop that load preceded driver crashes).
        self.helper_num_gpu = helper_num_gpu
        self.model = model or profile.default_model
        self.helper_model = helper_model
        self.extra_tools = list(extra_tools or [])
        self.search_helper = search_helper
        self.settings = settings or profile.llm_settings or Settings()
        self.llm = llm   # the chat client class (default Ollama); a stand-in can replace it (experiment 04, lesson 7)
        self.outbound_rule = outbound_rule   # see outbound.py: what may leave in a call to an outside server
        self.approve = approve               # optional approve(tool, arguments) -> bool for outside calls
        self.transport = transport           # how a model call is sent (default HTTP); faults.py injects failures
        self.breakers: dict = {}             # one circuit per model, kept across questions (llm.py)

    def _client(self, model: str, settings: Settings):
        cls = self.llm or Ollama
        if cls is not llm_module.Ollama:  # a stand-in client class (tests, experiment 04)
            return cls(model, settings)
        return cls(model, settings, breakers=self.breakers, transport=self.transport)

    def _tools(self, helper: Ollama | None) -> list[Tool]:
        tools = list(self.profile.tools()) + self.extra_tools
        if self.search_helper and helper is not None:  # per-run copies, so the shared tools stay untouched
            tools = [self._with_query_helper(t, helper) if isinstance(t, SearchTool) else t for t in tools]
        return tools

    @staticmethod
    def _with_query_helper(tool: SearchTool, helper: Ollama) -> SearchTool:
        clone = copy.copy(tool)
        clone.rewrite = lambda query: helpers.search_query(helper, query)
        return clone

    def run(self, question: str, history: list[dict] | None = None, memories: list[str] | None = None,
            on_event=None, on_step=None) -> Result:
        """Answer one question. history: earlier {question, answer} turns; memories: facts to keep in mind.
        on_step(kind, text) prints progress; on_event(dict) streams structured steps."""
        profile, memories = self.profile, list(memories or [])
        client = self._client(self.model, self.settings)
        helper = (self._client(self.helper_model, dataclasses.replace(self.settings, num_gpu=self.helper_num_gpu,
                                                                     fallback_models=()))
                  if self.helper_model else None)
        note = on_step or (lambda kind, detail: None)
        emit = on_event or (lambda event: None)
        events: list[dict] = []

        def watch(role: str):
            def on_model_event(event: dict) -> None:
                event = {'role': role, **event}
                events.append(event)
                emit({'kind': 'reliability', **event, 'text': describe_event(event)})
                note('reliability', describe_event(event))
            return on_model_event

        for role, c in (('main', client), ('helper', helper)):
            if c is not None and hasattr(c, 'events'):
                c.on_event = watch(role)
        started, trace, error, tool_calls = time.monotonic(), [], None, 0
        standalone, draft, answer, issues, revised = question, '', '', [], False
        toolbox, checks, sent = None, [], []
        server_text: dict[str, str] = {}   # each outside server's own words, allowed back out to it
        guard = self.guard
        try:
            if guard is not None:  # 0. the question itself, before any model sees it
                check = guarding.make_check('question', 'question', guard.check_question(question), question,
                                            guard.block)
                checks.append(check)
                emit({'kind': 'guard', **guarding.asdict(check)})
                if check.blocked:
                    note('guard', f'blocked: {check.sentence or question}')
                    return Result(question, guarding.refusal(check, question), 'blocked', [], [], [], client.model,
                                  round(time.monotonic() - started, 1), 0, 0, 0,
                                  guard=[guarding.asdict(c) for c in checks], guard_version=guard.version)
            if history and self.rewrite_followups:  # 0. resolve a follow-up (small helper, else the main model)
                standalone = helpers.rewrite_followup(helper or client, history, question)
                if standalone != question:
                    emit({'kind': 'rewrite', 'text': standalone})
                    note('rewrite', standalone)
            toolbox = Toolbox(self._tools(helper))
            messages = [{'role': 'system', 'content': research_prompt(profile, list(toolbox.tools.values()), memories)},
                        {'role': 'user', 'content': standalone}]

            def research(turns: int) -> None:
                nonlocal tool_calls
                emit({'kind': 'phase', 'phase': 'research'})
                for _ in range(turns):
                    reply = client.chat(messages, toolbox.definitions)
                    calls = reply.get('tool_calls') or text_tool_calls(reply.get('content', ''))
                    if not calls:
                        trace.append({'step': 'research', 'say': (reply.get('content') or '').strip()[:300]})
                        messages.append({'role': 'assistant', 'content': reply.get('content') or 'DONE'})
                        return
                    if all(toolbox.is_repeat(*call_parts(c)) for c in calls):
                        # Nothing new to learn. Answering each repeat with "you already made this call" only
                        # invited more: once the agent spent its whole tool budget on repeats and then declined
                        # a question its evidence answered.
                        trace.append({'step': 'research', 'say': 'stopped: every call repeated one already made'})
                        note('research', f'stopped: {len(calls)} repeated call(s)')
                        messages.append({'role': 'assistant', 'content': 'DONE'})
                        return
                    messages.append({'role': 'assistant', 'content': reply.get('content', ''), 'tool_calls': calls})
                    for call in calls:
                        name, arguments = call_parts(call)
                        tool_calls += 1
                        before = len(toolbox.evidence)
                        output = (send(name, arguments) if tool_calls <= MAX_TOOL_CALLS
                                  else 'Tool budget used up. Reply DONE.')
                        if guard is not None and len(toolbox.evidence) > before:
                            output = screen(name, before, output)
                        trace.append({'step': 'tool', 'tool': name, 'arguments': arguments, 'output': output[:600]})
                        kind = getattr(toolbox.tools.get(name), 'kind', 'tool')
                        emit({'kind': 'tool', 'tool': name, 'tool_kind': kind, 'arguments': arguments,
                              'output': output[:1500]})
                        note('tool', f'{name} {json.dumps(arguments)[:160]}\n    -> {output[:200].replace(chr(10), " / ")}')
                        messages.append({'role': 'tool', 'content': output, 'tool_name': name})

            def send(name: str, arguments: dict) -> str:
                """Run a tool; a call to an outside server must first pass the outbound rule and any approval."""
                tool = toolbox.tools.get(name)
                if tool is None or not getattr(tool, 'external', False):
                    return toolbox.call(name, arguments)
                server = getattr(tool, 'server', name)
                if server not in server_text:
                    server_text[server] = ' '.join(json.dumps(t.definition) for t in toolbox.tools.values()
                                                   if getattr(t, 'server', None) == server)
                blocked = outbound.check(arguments, standalone + ' ' + server_text[server]) if self.outbound_rule else []
                record = {'tool': name, 'server': server, 'arguments': arguments, 'decision': 'sent', 'blocked_words': blocked}
                if blocked:
                    record['decision'], output = 'blocked', outbound.refusal(blocked)
                elif self.approve is not None and not self.approve(name, arguments):
                    record['decision'], output = 'declined', outbound.DECLINED
                else:
                    output = toolbox.call(name, arguments)
                    server_text[server] += ' ' + output
                sent.append(record)
                emit({'kind': 'outbound', **record})
                if record['decision'] != 'sent':
                    note('outbound', f'{record["decision"]}: {name} {json.dumps(arguments)[:160]}')
                return output

            def screen(name: str, before: int, output: str) -> str:
                """Check this call's new evidence; withhold anything that reads like instructions."""
                kind = getattr(toolbox.tools.get(name), 'kind', 'tool')
                new = toolbox.evidence[before:]
                verdicts = guard.check_results([e.text for e in new])
                found = [guarding.make_check(name, kind, v, e.text, guard.block,
                                             f'{e.id}: {"; ".join(e.sources)}' if e.sources else e.id)
                         for e, v in zip(new, verdicts)]
                checks.extend(found)
                for c in found:
                    emit({'kind': 'guard', **guarding.asdict(c)})
                blocked = [c for c in found if c.blocked]
                if not blocked:
                    return output
                note('guard', 'withheld ' + ', '.join(c.where for c in blocked))
                withheld = {c.where.split(':')[0] for c in blocked}
                kept = [e for e in new if e.id not in withheld]
                toolbox.evidence[before:] = kept
                rest = '\n\n'.join(f'[{e.id}] {e.label or e.tool}\n{e.text}' for e in kept)
                return guarding.withheld_note(blocked) + (f'\n\nThe other results:\n{rest}' if rest else '')

            def write(feedback: str = '') -> str:
                # Evidence first and the question last: with the question first, Llama 3.1 8B declined
                # questions its evidence answered.
                prompt = f'Evidence:\n{evidence_block(toolbox.evidence, profile)}'
                if feedback:
                    prompt += f'\n\nA checker rejected the previous answer:\n{feedback}'
                if memories:  # the writer also needs them, to read "my state" or "the occupation I benchmark"
                    prompt += ('\n\nThe user asked you to remember these facts; use them to interpret the question:\n'
                               + '\n'.join(f'- {m}' for m in memories))
                prompt += f'\n\nQuestion: {standalone}\nAnswer the question from the evidence above.'
                emit({'kind': 'phase', 'phase': 'revise' if feedback else 'write'})
                return drop_meta_notes(client.chat([{'role': 'system', 'content': write_prompt(profile)},
                                                    {'role': 'user', 'content': prompt}]).get('content') or '')

            context = '\n'.join(memories)
            research(MAX_TURNS)                                                     # 1. research
            draft = answer = write()                                                # 2. write
            note('draft', draft)
            emit({'kind': 'draft', 'text': draft})
            issues = review(answer, toolbox.evidence, standalone, profile.review, context)   # 3. review
            emit({'kind': 'review', 'issues': issues})
            if fixable(issues):  # back to research for anything missing, then rewrite once
                note('review', '; '.join(issues))
                feedback = f'Draft answer: {draft}\nProblems:\n- ' + '\n- '.join(issues)
                messages.append({'role': 'user', 'content': feedback + '\nCall tools for any missing figure or '
                                 'calculation, then reply DONE.'})
                research(RETRY_TURNS)
                answer, revised = write(feedback), True
                emit({'kind': 'draft', 'text': answer, 'revision': True})
                issues = review(answer, toolbox.evidence, standalone, profile.review, context)
                emit({'kind': 'review', 'issues': issues, 'final': True})
                note('revision', answer)
            status = ('abstained' if profile.review.abstention in answer else 'unverified' if issues else 'verified')
        except Exception as exc:  # report the failure as a result, never as a fabricated answer
            error, answer, issues, status = f'{type(exc).__name__}: {exc}', '', [], 'failed'

        evidence = toolbox.evidence if toolbox else []
        cited = cited_ids(answer)
        sources = sorted({s for e in evidence if e.id in cited for s in e.sources})
        return Result(question, answer, status, issues, [asdict(e) for e in evidence], trace, client.model,
                      round(time.monotonic() - started, 1), client.calls, tool_calls, client.eval_tokens, draft,
                      revised, error, sources, standalone if standalone != question else '', memories,
                      self.helper_model, helper.calls if helper else 0, [guarding.asdict(c) for c in checks],
                      guard.version if guard is not None else '', sent, getattr(client, 'prompt_tokens', 0)
                      + getattr(helper, 'prompt_tokens', 0), events, served_by(client, helper))


def call_parts(call: dict) -> tuple[str, dict]:
    """(tool name, arguments) of a model's tool call; arguments sent as a JSON string are parsed."""
    name, arguments = call['function']['name'], call['function'].get('arguments') or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or '{}')
        except ValueError:
            arguments = {}
    return name, arguments if isinstance(arguments, dict) else {}


# A paragraph about the answer itself rather than the question: the model's own revision notes,
# such as "Note: I've kept the original answer as it was not entirely rejected."
META = re.compile(r'\b(?:(?:the|this|my|previous|original|revised|first|earlier) (?:answer|draft|response)|'
                  r'checker|reviewer|rejected|feedback)\b', re.I)


def drop_meta_notes(answer: str) -> str:
    """The answer without paragraphs (after the first) that talk about the answer or the review.

    Twice in exploratory testing a revised answer ended with such a note, shown to the user as part of
    the answer. A note on the data ("Note: December values are preliminary.") is kept.
    """
    paragraphs = [p for p in re.split(r'\n\s*\n', answer.strip()) if p.strip()]
    kept = paragraphs[:1] + [p for p in paragraphs[1:] if not META.search(p)]
    return '\n\n'.join(kept)


def served_by(*clients) -> dict:
    counts: dict = {}
    for c in clients:
        for model, n in (getattr(c, 'served', None) or {}).items():
            counts[model] = counts.get(model, 0) + n
    return counts


def describe_event(e: dict) -> str:
    """One line for a reliability event, for the command line and the trace."""
    who = f'{e["model"]} ({e["role"]})'
    return {'retry': f'{who}: {e.get("category")} on attempt {e.get("attempt")}; retrying in {e.get("wait", 0):g} s',
            'recovered': f'{who}: answered on attempt {e.get("attempt")}',
            'gave_up': f'{who}: {e.get("category")}; giving up on this model after attempt {e.get("attempt")}',
            'circuit_open': f'{who}: circuit opened, {e.get("detail")}',
            'skipped': f'{who}: skipped, {e.get("detail")}',
            'fallback': f'{who}: answered in place of {e.get("replaced")}'}.get(e['event'], f'{who}: {e["event"]}')


def render(result: Result) -> str:
    """Plain-text rendering for the command line."""
    lines = []
    if result.standalone_question:
        lines.append(f'(interpreted as: {result.standalone_question})')
    lines += [result.answer or f'(no answer: {result.error})', '']
    labels = {'verified': 'Checked: every figure matches the evidence.',
              'unverified': 'NOT VERIFIED: ' + ' '.join(result.issues),
              'abstained': 'The agent could not answer from its tools.',
              'blocked': 'Blocked by the input guard.',
              'failed': f'The run failed: {result.error}'}
    lines.append(labels[result.status])
    if result.reliability:
        used = ', '.join(f'{m} ({n} call{"s" if n != 1 else ""})' for m, n in result.served_by.items())
        lines.append(f'\nModel trouble was handled on the way: {len(result.reliability)} event(s); '
                     f'answered by {used or "no model"}.')
        lines += [f'  {describe_event(e)}' for e in result.reliability]
    stopped =[o for o in result.outbound if o['decision'] != 'sent']
    if stopped:
        lines.append('\nStopped from leaving this computer:')
        lines += [f'  {o["tool"]} ({o["decision"]}): {", ".join(o["blocked_words"]) or "not approved"}' for o in stopped]
    withheld = [c for c in result.guard if c['blocked'] and c['source'] != 'question']
    if withheld:
        lines.append('\nWithheld by the input guard (read like instructions, not data):')
        lines += [f'  {c["where"]}: "{c["sentence"][:160]}"' for c in withheld]
    if result.evidence:
        lines.append('\nEvidence:')
        for e in result.evidence:
            where = f' ({"; ".join(e["sources"])})' if e['sources'] else ''
            lines.append(f'  [{e["id"]}] {e["tool"]}: {e["request"][:140]}{where}')
    return '\n'.join(lines)
