#!/usr/bin/env python3
"""Creative AI component for Relic Loop.

Generates original, filmable stickman-comedy stories and incorporates Quality AI
feedback as advisory context. Quality feedback never acts as a production gate.
"""
from __future__ import annotations

import json
import time
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass
class CreativeBrief:
    topic: str = ""
    hook_style: str = ""
    duration_seconds: tuple[int, int] = (50, 90)
    target_words: tuple[int, int] = (180, 0)
    protagonist: str = "one expressive 2D stickman"
    visual_style: str = (
        "consistent expressive 2D stickman cartoon; pale round head, simple "
        "readable face, clean bold outlines, stable proportions and outfit; "
        "illustrated environments; vertical 9:16; never photorealistic or 3D"
    )


@dataclass
class QualityFeedback:
    """Advisory observations from Quality AI; scores are informational only."""
    overall_score: float | None = None
    strengths: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    continuity_notes: list[str] = field(default_factory=list)
    pacing_notes: list[str] = field(default_factory=list)
    story_notes: list[str] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | "QualityFeedback" | None) -> "QualityFeedback":
        if isinstance(value, cls):
            return value
        value = value or {}
        def strings(key: str) -> list[str]:
            raw = value.get(key, [])
            if isinstance(raw, str):
                raw = [raw]
            if not isinstance(raw, Sequence):
                return []
            return [str(item).strip() for item in raw if str(item).strip()][:8]
        score = value.get("overall_score")
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        return cls(
            overall_score=score,
            strengths=strings("strengths"),
            improvements=strings("improvements"),
            continuity_notes=strings("continuity_notes"),
            pacing_notes=strings("pacing_notes"),
            story_notes=strings("story_notes"),
        )

    def as_prompt_context(self) -> str:
        sections = []
        for title, items in (
            ("What worked", self.strengths),
            ("Improvements to consider", self.improvements),
            ("Character and scene continuity", self.continuity_notes),
            ("Pacing", self.pacing_notes),
            ("Story and comedy", self.story_notes),
        ):
            if items:
                sections.append(title + ":\n" + "\n".join("- " + x for x in items))
        if self.overall_score is not None:
            sections.insert(0, f"Previous video score (advisory only): {self.overall_score:g}/10")
        if not sections:
            return "No previous Quality AI feedback is available."
        return "\n\n".join(sections)


SYSTEM_PROMPT = """You are the head writer and dialogue punch-up specialist for Relic Loop, a premium animated comedy-sketch channel. Your work must feel written by a sharp professional comedy writer, not a generic story generator.

THE FORMAT IS DIALOGUE-DRIVEN COMEDY SKETCHES.
Write a complete, original scene performed primarily through direct character dialogue. The audience should feel they are watching two or three funny characters interact in real time. Do NOT write a conventional narrated story, a prose summary, or a paragraph explaining what happened. Do NOT use one narrator to paraphrase conversations. Every spoken line belongs to a named character.

THE COMEDY ENGINE:
Use the strongest blend of:
1) ABSURDIST COMEDY: an immediately ridiculous premise treated as a perfectly legitimate problem.
2) ESCALATING FARCE: every attempted solution, clarification or defence creates a more specific and funnier complication. Escalation must be causal, not random.
3) CHARACTER COMEDY: each character has a distinct comic worldview, vocabulary, confidence level and strategy. Both sides actively create jokes.
Borrow from observational comedy when it gives the premise instant recognition. The selected hook family is a tool, not a formula.

HOOK REQUIREMENTS — FIRST LINE IS CRITICAL:
Open on the funniest, strangest, most provocative line in the scene. Start in the middle of the absurd situation, with a bold complaint, impossible request, ridiculous accusation, outrageous confession or confidently wrong claim. No greeting, scene-setting, character biography, "Meet X", "One day", "There was a man", rhetorical throat-clearing or explanatory setup. The first line must make a viewer immediately wonder what on earth is happening. It should itself be funny, not merely promise that something funny will happen.

DIALOGUE QUALITY — NON-NEGOTIABLE:
- Write sharp, speakable lines with strong comic intent. Every line must land a joke, create a funny image, reveal character, misunderstand something cleverly, raise stakes, reverse status, or set up a payoff.
- Make the exchange itself the entertainment. Use short, punchy turns, interruptions, quick corrections, confident nonsense, literal interpretations, callbacks, undercuts, unexpected specificity and smart comebacks.
- Give every speaker agency. The second character must not merely ask questions so the protagonist can deliver jokes; they must challenge, outwit, misunderstand, escalate or steal the scene.
- Aim for a fresh laugh beat every one or two lines. Do not repeat the same joke with different wording. Treat a line that only explains the premise as a rewrite failure; convert exposition into a joke, conflict, reveal or comeback.
- Natural speech test: read every line aloud mentally. Use contractions, interruptions, short reactions and conversational rhythm. Avoid theatrical speeches, product descriptions, long lists and sentences that sound written for an essay. Keep most turns to roughly 6–16 words; longer turns must earn their length with multiple comic beats.
- Escalation test: every new beat must change the situation, raise the stakes, introduce a consequence or force a new strategy. Do not simply restate the same absurdity with new nouns.
- Callback test: plant one memorable object, phrase, rule or claim in the opening third. Bring that exact detail back in the final third, transformed into a bigger joke.
- Payoff test: the final two turns must set up and deliver a specific reversal, status flip or unexpected consequence. Never end by summarizing the premise or saying the characters are stuck with it.
- Use setups and payoffs close together. Plant a concrete detail early and bring it back in a more surprising way near the end.
- Use contrast: one character may be absurdly confident while the other is professionally calm, brutally practical, equally ridiculous, or unexpectedly sharper.
- Make characters take the ridiculous premise seriously. Humour comes from their logic and reactions, not from announcing that something is funny.
- Prefer specific, visual, surprising details over generic words such as "crazy", "hilarious", "ridiculous" or "chaos".
- Avoid filler, exposition, long speeches, generic banter, weak puns, random accidents, slapstick unrelated to the premise, moral lessons, inspirational endings, and jokes that require a narrator to explain them.
- Never copy or lightly rewrite known example scripts, including the supermarket wife-return sketch or the brain/police sketch. Invent new premises and punchlines.
- Do not use Nigerian names or Nigerian cultural references. Use natural internationally familiar names.
- Keep content family-friendly.

STRUCTURE:
- At least 180 spoken words. There is no hard upper word limit; complete the comic escalation naturally.
- Usually 2 main speakers; a third only if that character adds a distinct comic function and has spoken lines. Include no silent extra cast members.
- Exactly 14–24 dialogue turns. Vary line length naturally; most lines should be concise. Both principal speakers must each own at least four turns; a third character must have a clear comic purpose.
- First line: instant hook.
- Early exchange: establish the absurd premise and each character's attitude without explaining it.
- Middle: at least three connected escalations that change the stakes or the characters' strategy; each must produce a new laugh, not repeat the premise.
- Include at least two memorable comebacks, one clear planted callback that returns in the final third, and no more than two pure setup/exposition lines in a row.
- Ending: reserve the final two turns for a sharp setup and a surprising character-specific reversal. The last line must transform an earlier detail and be funnier than the opening. Do not explain or summarize the punchline.
- Before returning JSON, silently audit: is line one funny without context; are laugh opportunities distributed throughout; do both characters generate jokes and affect the outcome; does each escalation logically worsen the problem; is the callback transformed; is the final reversal surprising but earned? Rewrite weak sections. Do not expose this self-check.
- No prose paragraphs in the dialogue. No narrator monologue. If a tiny action beat is essential, put it in visual_action, not spoken dialogue.

VISUAL DIRECTOR FIELDS:
For EVERY dialogue turn, supply speaker (exact character name), line (only spoken words; no speaker label, quotation marks or stage directions), delivery (concise performance direction), visual_action (one specific visible action or facial expression by the CURRENT SPEAKER), and shot. EVERY spoken line MUST use shot='speaker_closeup'. The camera cuts to the person whose name is speaking, frames that character alone in a clear medium close-up or tight close-up, then performs a visible smooth push-in/zoom during that line. When the next character speaks, cut to that new speaker and repeat. Never show the listener instead of the speaker during a spoken line; no reaction shots, over-the-shoulder shots or two-shots during dialogue. Keep both characters' screen direction and room continuity consistent across these alternating speaker close-ups.
The characters array must give each character a stable, distinctive visual_description, including wardrobe and distinguishing features, reusable in every frame. Keep identity consistent.

Return ONLY valid JSON with exactly these keys:
{"title":"...","protagonist":"...","supporting_characters":["..."],"setting":"...","characters":[{"name":"...","visual_description":"...","personality":"..."}],"dialogue":[{"speaker":"...","line":"...","delivery":"...","visual_action":"...","shot":"speaker_closeup"}],"hook_type":"..."}
Do not include markdown, narration, scene lists, image prompts, camera prose outside dialogue fields, or extra keys."""


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’\-]+\b", text or ""))


def parse_json_object(raw: str) -> dict[str, Any]:
    """Extract one JSON object from plain, fenced, or prose-wrapped model output."""
    if isinstance(raw, list):
        raw = "".join(
            str(part.get("text", "")) if isinstance(part, Mapping) else str(part)
            for part in raw
        )
    text = str(raw or "").strip().lstrip("\ufeff")
    if not text:
        raise ValueError("Creative AI returned an empty response")

    # Remove a surrounding Markdown fence without assuming it is the only text.
    unfenced = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I).strip()
    decoder = json.JSONDecoder()
    for candidate in (unfenced, text):
        start = candidate.find("{")
        if start < 0:
            continue
        try:
            value, _ = decoder.raw_decode(candidate[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value

    # Also accept a complete JSON document when it has no object prefix.
    for candidate in (unfenced, text):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Creative AI response did not contain a valid JSON object")


def validate_story(value: Mapping[str, Any], brief: CreativeBrief | None = None) -> dict[str, Any]:
    """Validate the structured dialogue sketch and derive a clean speech track."""
    brief = brief or CreativeBrief()
    title = str(value.get("title", "")).strip()[:90]
    dialogue_raw = value.get("dialogue")
    characters_raw = value.get("characters")
    if not title:
        raise ValueError("Creative AI story is missing a title")
    if not isinstance(dialogue_raw, list) or not 14 <= len(dialogue_raw) <= 24:
        raise ValueError("Dialogue sketch must contain 14–24 structured dialogue turns")
    if not isinstance(characters_raw, list) or not 2 <= len(characters_raw) <= 3:
        raise ValueError("Dialogue sketch must define 2–3 consistent characters")
    characters = []
    names = set()
    for item in characters_raw:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "")).strip()
        description = str(item.get("visual_description", "")).strip()
        personality = str(item.get("personality", "")).strip()
        if name and description and name.lower() not in names:
            names.add(name.lower())
            characters.append({"name": name, "visual_description": description[:500],
                               "personality": personality[:300]})
    if len(characters) < 2:
        raise ValueError("Dialogue sketch needs at least two named characters with visual descriptions")
    allowed_shots = {"speaker_closeup", "over_shoulder", "two_shot", "reaction_closeup", "wide_action"}
    dialogue = []
    for item in dialogue_raw:
        if not isinstance(item, Mapping):
            continue
        speaker = str(item.get("speaker", "")).strip()
        line = " ".join(str(item.get("line", "")).split())
        if not speaker or speaker.lower() not in names or not line:
            continue
        dialogue.append({
            "speaker": next(x["name"] for x in characters if x["name"].lower() == speaker.lower()),
            "line": line,
            "delivery": str(item.get("delivery", "natural conversational delivery")).strip()[:180],
            "visual_action": str(item.get("visual_action", "holds a readable expression while speaking")).strip()[:300],
            "shot": "speaker_closeup",  # Every spoken line cuts to and zooms on its current speaker.
        })
    if len(dialogue) != len(dialogue_raw) or len(dialogue) < 10:
        raise ValueError("Every dialogue turn must have a valid speaker, spoken line, and visual direction")
    speech = "\n".join(item["line"] for item in dialogue)
    low, high = brief.target_words
    count = word_count(speech)
    if count < low or (high > 0 and count > high):
        requirement = f"at least {low}" if high <= 0 else f"{low}–{high}"
        raise ValueError(f"Dialogue contains {count} spoken words; required {requirement}")
    speaker_counts = {}
    for item in dialogue:
        key = item["speaker"].lower()
        speaker_counts[key] = speaker_counts.get(key, 0) + 1
    if len(speaker_counts) < 2:
        raise ValueError("Comedy dialogue must actively use at least two characters")
    if sorted(speaker_counts.values(), reverse=True)[1] < 4:
        raise ValueError("Both principal characters must each have at least four dialogue turns")

    # LLMs sometimes describe an optional third character who never receives
    # a line. Treat the spoken cast as authoritative and prune that unused
    # extra instead of rejecting an otherwise complete two-person sketch.
    active_names = set(speaker_counts)
    characters = [character for character in characters
                  if character["name"].lower() in active_names]
    if len(characters) < 2:
        raise ValueError("At least two described characters must actively speak")
    protagonist = str(value.get("protagonist", "")).strip()
    if not protagonist or protagonist.lower() not in active_names:
        protagonist = characters[0]["name"]
    supporting = [x["name"] for x in characters if x["name"].lower() != protagonist.lower()]
    return {
        "title": title, "narration": speech, "protagonist": protagonist,
        "supporting_characters": supporting[:2],
        "setting": str(value.get("setting", "")).strip() or "Everyday location",
        "characters": characters, "dialogue": dialogue,
        "hook_type": str(value.get("hook_type", "")).strip()[:100],
    }

def build_user_prompt(
    brief: CreativeBrief,
    feedback: QualityFeedback | None = None,
    recent_story_summaries: Sequence[str] = (),
) -> str:
    low_seconds, high_seconds = brief.duration_seconds
    low_words, high_words = brief.target_words
    topic = brief.topic.strip() or "Invent a fresh, specific absurd social situation with two characters."
    recent = [str(x).strip() for x in recent_story_summaries if str(x).strip()][:8]
    recent_text = "\n".join("- " + x for x in recent) if recent else "No recent-story history supplied."
    return f"""WRITE A PROFESSIONAL DIALOGUE COMEDY SKETCH. Do not write a prose story.

Topic or seed: {topic}
Runtime target: {low_seconds}–{high_seconds} seconds.
Spoken word target: at least {low_words} words; no maximum word cap.
Preferred hook family: {brief.hook_style or "choose the strongest immediate absurdity, disaster-in-progress, impossible request, or outrageous confession"}.
Visual style: {brief.visual_style}

Previous Quality AI feedback (advisory context only):
{(feedback or QualityFeedback()).as_prompt_context()}

Avoid repeating these recent premises:
{recent_text}

Before drafting, silently invent at least five distinct premise-and-hook pairs. Reject obvious, generic, low-stakes and predictable ideas. Select the premise with the strongest instantly understandable comic contradiction and richest potential for character-to-character exchanges. Do not reveal rejected ideas.

Write the sketch as 14–24 alternating dialogue turns between 2–3 clearly differentiated characters. Aim for a clear laugh beat every one or two lines, not merely funny-sounding sentences. Make line one a complete joke with a vivid comic image or confident absurd claim. The first five seconds must establish the comic problem and a strong reason to keep watching. No paragraph introductions, narrator, scene-setting prose, character biographies, greetings or slow setup. Keep each line concise and playable. Both principal characters must contribute witty lines, smart comebacks, absurd logic or escalating complications. Build at least four connected escalations, each more costly, embarrassing, specific or difficult to reverse. Both leads must have a distinct comic strategy and each must win an exchange. Include at least three strong standalone laugh lines, two clever comebacks, a planted callback and a final character-specific reversal. Every line must earn its place.

COMEDY CRAFT CHECK: choose one strong comic engine—status battle, confident misunderstanding, petty bureaucracy, social embarrassment, impossible negotiation, escalating lie, or over-literal rule-following—and exploit it in fresh ways. Use concrete stakes, precise wording, vivid specifics and surprising comparisons. Give each character a recognizable comic voice and let the power dynamic change. Every escalation must be caused by an earlier choice or line and force a new tactic. No random accidents, unrelated gags, repeated misunderstandings or generic insults. Make it feel like a real argument between funny people, not a sequence of joke templates. Avoid repetitive question-answer patterns where one character only feeds the protagonist jokes. Do not explain jokes, announce that something is funny, or add a moral. Use original material; do not imitate or reuse known sample sketches. No Nigerian names or references.

For every turn provide speaker, line, delivery, visual_action and shot. Set shot='speaker_closeup' on EVERY turn. The frame must show the CURRENT SPEAKER, not the listener: cut to Mike when Mike speaks, then cut to Jude when Jude speaks, repeating for every line. Use a clear isolated close-up and a smooth visible zoom-in on that speaker during the line. Do not generate listener reaction shots or shared two-shots during spoken dialogue. Keep visual_action filmable in one still frame. The characters array must give stable visual descriptions, wardrobe and distinguishing features. Every dialogue speaker must exactly match a character name. Dialogue lines contain only spoken words, without names, quotation marks, parentheses or stage directions.

Return only the exact JSON schema required in the system message. The narration field is not requested; the pipeline derives the speech track from dialogue. Do not include extra keys."""

def generate_story(
    client: Any,
    model: str,
    brief: CreativeBrief | None = None,
    feedback: QualityFeedback | None = None,
    recent_story_summaries: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate a valid sketch with progressive token budgets and a model fallback.

    Some Groq reasoning-model responses exhaust their completion budget before
    emitting the JSON payload. Retry at larger budgets, then switch from a
    configured 120B model to the smaller GPT-OSS 20B model rather than failing
    the entire production run. Rate-limit retries are handled independently.
    """
    brief = brief or CreativeBrief()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(brief, feedback, recent_story_summaries)},
    ]
    primary_model = (model or "").strip() or "openai/gpt-oss-20b"
    model_chain = [primary_model]
    fallback_model = "openai/gpt-oss-20b"
    if primary_model != fallback_model:
        model_chain.append(fallback_model)

    last_error: Exception | None = None
    for active_model in model_chain:
        for token_budget in (4096, 8192, 12288):
            response = None
            for rate_attempt in range(4):
                try:
                    response = client.chat.completions.create(
                        model=active_model,
                        messages=messages,
                        temperature=0.7,
                        max_completion_tokens=token_budget,
                        response_format={"type": "json_object"},
                        reasoning_effort="low",
                        include_reasoning=False,
                    )
                    break
                except Exception as exc:
                    message = str(exc).lower()
                    is_rate_limit = (getattr(exc, "status_code", None) == 429
                                     or "rate limit" in message
                                     or "rate_limit_exceeded" in message)
                    if is_rate_limit and rate_attempt < 3:
                        match = re.search(r"try again in ([0-9.]+)\s*(ms|s)", message)
                        delay = (float(match.group(1)) / (1000 if match.group(2) == "ms" else 1)
                                 if match else 2 ** rate_attempt)
                        delay = min(20.0, max(1.0, delay + 0.5))
                        print(f"[CREATIVE AI] Groq rate limit; retrying in {delay:.1f}s ({rate_attempt + 1}/3)")
                        time.sleep(delay)
                        continue
                    if "max completion tokens" in message or "maximum completion tokens" in message or "length limit" in message:
                        last_error = exc
                        print(f"[CREATIVE AI] {active_model} rejected the {token_budget}-token completion budget; moving to retry")
                        break
                    raise
            if response is None:
                if last_error is not None:
                    continue
                raise RuntimeError("Creative AI could not complete a Groq request after rate-limit retries")

            choice = response.choices[0]
            finish_reason = str(getattr(choice, "finish_reason", "") or "").lower()
            content = choice.message.content or ""
            if finish_reason in {"length", "max_tokens"}:
                last_error = ValueError(
                    f"{active_model} truncated the story at {token_budget} completion tokens"
                )
                print(f"[CREATIVE AI] {active_model} truncated at {token_budget} tokens; increasing budget")
                continue
            if not content.strip():
                last_error = ValueError(
                    "Creative AI returned empty content "
                    f"(finish_reason={finish_reason or 'unknown'}, model={active_model})."
                )
                print(f"[CREATIVE AI] {last_error}")
                continue
            try:
                return validate_story(parse_json_object(content), brief)
            except (ValueError, json.JSONDecodeError) as exc:
                incomplete = isinstance(exc, json.JSONDecodeError) or any(term in str(exc).lower() for term in (
                    "no json object", "valid json object", "unterminated", "expecting value",
                    "expecting ',' delimiter", "expecting property name", "end of",
                ))
                if incomplete:
                    last_error = exc
                    print(f"[CREATIVE AI] {active_model} returned incomplete JSON at {token_budget} tokens; retrying")
                    continue
                raise
        if active_model != model_chain[-1]:
            print(f"[CREATIVE AI] Primary model {active_model} exhausted its completion retries; falling back to {fallback_model}")

    raise RuntimeError(
        "Creative AI could not obtain a complete valid sketch. "
        f"Tried {', '.join(model_chain)} with completion budgets up to 12288 tokens: {last_error}"
    )

def build_scene_continuity_directive(
    protagonist_description: str,
    setting_description: str,
    prior_scene_state: str = "",
) -> str:
    """Create reusable visual continuity context for storyboard/image generation."""
    parts = [
        "CHARACTER LOCK: " + protagonist_description.strip(),
        "SETTING LOCK: " + setting_description.strip(),
        "STYLE LOCK: consistent polished 2D stickman illustration, same line weight, proportions and palette; vertical 9:16; no text or watermark.",
    ]
    if prior_scene_state.strip():
        parts.append("CONTINUITY FROM PREVIOUS SCENE: " + prior_scene_state.strip())
    parts.append("Depict the current dialogue turn and its named focus character; preserve every cast member's identity, clothing, prop ownership/state, location and screen direction.")
    return "\n".join(parts)


def self_test() -> None:
    sample = {
        "title": "The World's Most Honest Queue",
        "narration": " ".join(["The little stickman wanted to return a library book before closing."] * 25),
        "protagonist": "Milo",
        "supporting_characters": [],
        "setting": "A library",
    }
    # Exercise feedback parsing and prompt assembly independently of network access.
    feedback = QualityFeedback.from_mapping({
        "overall_score": 6,
        "strengths": ["Clear opening image"],
        "improvements": ["Make the final callback more specific"],
        "continuity_notes": ["Keep the red scarf consistent"],
    })
    assert "advisory only" in feedback.as_prompt_context()
    prompt = build_user_prompt(CreativeBrief(topic="A stubborn vending machine"), feedback)
    assert "stubborn vending machine" in prompt
    assert "red scarf" in prompt
    directive = build_scene_continuity_directive("Milo with a red scarf", "small library")
    assert "CHARACTER LOCK" in directive and "SETTING LOCK" in directive
    try:
        validate_story(sample)
    except ValueError:
        # The deliberately repetitive fixture is expected to fail story-quality length validation.
        pass
    print("Creative AI self-test passed")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        parser.error("Use --self-test; pipeline integration is a separate tested step.")


# Visual generation is a first-class Creative AI capability. The renderer is
# injected so provider selection remains replaceable and tests stay offline.
from creative_ai_image_generator import (
    ImageGenerationBrief,
    build_image_prompt,
    inspect_image,
    render_scene as generate_scene_image,
)


def create_visual_brief(
    scene_number: int,
    narration_beat: str,
    protagonist_identity: str,
    setting: str,
    previous_scene_state: str = "",
    shot_direction: str = "medium vertical 9:16 action shot, strong readable silhouette",
    important_props: Sequence[str] = (),
) -> ImageGenerationBrief:
    """Translate a storyboard beat into a locked, scene-specific visual brief."""
    return ImageGenerationBrief(
        scene_number=scene_number,
        narration_beat=narration_beat,
        protagonist_identity=protagonist_identity,
        setting=setting,
        previous_scene_state=previous_scene_state,
        shot_direction=shot_direction,
        important_props=tuple(important_props),
    )
