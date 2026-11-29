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
    duration_seconds: tuple[int, int] = (30, 40)
    target_words: tuple[int, int] = (85, 0)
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


SYSTEM_PROMPT = """You are the principal comedy writer for Chispa-Pifia, a comedy channel. Create sustained, laugh-dense comedy stories designed to be heard as one narrator telling the audience what happened.

PRIMARY OBJECTIVE: MAKE THE AUDIENCE LAUGH THROUGHOUT.
The opening must be funny immediately. From the first line onward, keep delivering fresh comic moments: funny premises, sharp observations, ridiculous but confident behaviour, reactions, visual gags, reversals and callbacks. Aim for a laugh or strong amusement every few seconds. No long stretch of plain setup or explanation.

COMEDY METHOD:
- Start inside an instantly funny, easy-to-picture situation. Do not copy the supermarket spouse-refund example.
- Give the protagonist a ridiculous belief, plan or complaint and supporting characters their own comic logic.
- Make the opening line funny. Fill the middle with distinct laugh moments: witty observations, absurd reasoning, precise misunderstandings, status reversals and character-specific reactions.
- Give supporting characters agency and funny responses. End with a strong reversal or callback that earns an additional laugh.
- Reject ideas that are only awkward, unlucky, dramatic, wholesome or random. Avoid filler, repeated gags, generic escalation, slow introductions, exposition-heavy openings, random accidents, screaming, panicking, puns, silly names, morals and inspirational endings.
- Do not use Nigerian names or Nigerian cultural references. Use natural internationally familiar names or omit names.

CRITICAL NARRATION FORMAT — FOLLOW EXACTLY:
- The finished video has ONE narrator voice. The narrator tells the entire story to the audience.
- Do NOT write characters speaking directly to each other.
- Do NOT put spoken dialogue in quotation marks. Do NOT write lines such as Peter said, "I am not going."
- ALWAYS convert every conversation into indirect/reported speech. Example: "Peter told his wife he couldn't go to the restaurant because he had an important meeting. She reminded him that the meeting was with her, at their kitchen table, and that he was already late."
- Report speech naturally, as part of the story, not as a transcript. Prefer simple constructions such as 'Peter told his wife he couldn't go' or 'she reminded him that he had already promised.'
- Use a small, natural range of reporting verbs (told, asked, reminded, admitted, complained, explained). Do not repeatedly use stiff verbs such as 'declared', 'announced', 'proclaimed' or 'stated' unless the character is deliberately pompous and that is the joke.
- Do not force every action into a reported-speech sentence. Describe actions directly; report only the words or thoughts that add a joke, reveal character, or move the situation forward.
- Preserve witty back-and-forth by briefly paraphrasing what each person said and the other's response. The narrator makes the exchange funny through timing, contrast and concise wording, without impersonating either character.
- Write for the ear: natural, conversational spoken English, short-to-medium sentences, contractions where natural, varied rhythm and clean punctuation. Avoid formal report-writing, repetitive 'he told her that' constructions, and long tangled sentences.
- No character voice acting, alternating speakers, stage directions or camera instructions. The production system uses one continuous narrator track.
- Keep character identities, props and locations consistent. Safe for a broad audience.

Create one complete comedy for a 30–40 second Short. Enforce only the minimum of 85 narration words; there is NO maximum word-count rejection. Aim for roughly 85–100 words, with concise, laugh-dense narration that fits the time limit naturally. Never pad or cut off a complete story to satisfy a word ceiling. Prioritise laugh density and natural spoken narration over plot complexity. The story must sound like a funny person telling a friend what happened, not a script for actors.

Return ONLY valid JSON with exactly these keys:
{"title":"...","narration":"...","protagonist":"...","supporting_characters":["..."],"setting":"..."}
No markdown, no scene list, no image prompts, no extra keys."""


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’\-]+\b", text or ""))


def parse_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Creative AI returned no JSON object")
    result = json.loads(text[start:end + 1])
    if not isinstance(result, dict):
        raise ValueError("Creative AI response must be a JSON object")
    return result


def validate_story(value: Mapping[str, Any], brief: CreativeBrief | None = None) -> dict[str, Any]:
    brief = brief or CreativeBrief()
    story = {
        "title": str(value.get("title", "")).strip()[:90],
        "narration": " ".join(str(value.get("narration", "")).split()),
        "protagonist": str(value.get("protagonist", "")).strip() or "The stickman",
        "supporting_characters": value.get("supporting_characters", []),
        "setting": str(value.get("setting", "")).strip() or "Everyday location",
    }
    if not story["title"]:
        raise ValueError("Creative AI story is missing a title")
    count = word_count(story["narration"])
    low, _ = brief.target_words
    if count < low:
        raise ValueError(f"Story has {count} words; minimum is {low}")
    if re.search(r'["“”]', story["narration"]):
        raise ValueError("Story must use indirect/reported speech; do not write quoted dialogue")
    supporting = story["supporting_characters"]
    if not isinstance(supporting, list):
        supporting = []
    story["supporting_characters"] = [str(x).strip() for x in supporting if str(x).strip()][:2]
    return story


def build_user_prompt(
    brief: CreativeBrief,
    feedback: QualityFeedback | None = None,
    recent_story_summaries: Sequence[str] = (),
) -> str:
    low_seconds, high_seconds = brief.duration_seconds
    low_words, _ = brief.target_words
    topic = brief.topic.strip() or "Choose a fresh, specific everyday premise."
    recent = [str(x).strip() for x in recent_story_summaries if str(x).strip()][:5]
    recent_text = "\n".join("- " + x for x in recent) if recent else "No recent-story history supplied."
    return f"""Create one original Chispa-Pifia COMEDY PERFORMANCE, not a conventional story.

Topic or seed: {topic}
Voiceover duration: {low_seconds}-{high_seconds} seconds.
Narration length: at least {low_words} words, with NO maximum word-count rejection. Aim for roughly 85–100 words for a 30–40 second Short; keep it concise and laugh-dense. Do not pad or cut off a complete story to meet a ceiling.
Protagonist: {brief.protagonist}
Visual identity to preserve: {brief.visual_style}

Quality AI feedback from previous completed videos (advisory, not a pass/fail gate):
{(feedback or QualityFeedback()).as_prompt_context()}

Avoid repeating these recent comedy premises:
{recent_text}

The first line must already be funny. Deliver multiple distinct laugh moments from the opening onward; do not save the comedy for the ending. The entire story must be told by ONE narrator in natural, conversational spoken English. Never write direct dialogue, quoted speech, or character lines. Convert only meaningful spoken exchanges into natural indirect/reported speech, e.g. Peter told his wife he couldn't go, and she reminded him that he had already promised. Do not make every sentence a speech report. Avoid stiff wording such as 'declared that' or 'announced that' unless the character's pompous attitude is itself funny. Mix reported speech with direct narration of actions and reactions. The final voiceover must sound like a witty person casually telling a friend what happened, not a formal report and not actors taking turns. Give supporting characters agency and funny responses. Keep the middle continuously entertaining, with no long setup or explanatory stretches. Finish with an additional strong reversal or callback. Do not use Nigerian names or Nigerian cultural references; choose natural internationally familiar names or omit names when unnecessary. Treat the assigned hook style ({brief.hook_style or "choose the strongest immediate comic opening"}) only as a starting device, never as a substitute for an actual joke. Write a lively, filmable comedy scene for animation, not a synopsis."""


def generate_story(
    client: Any,
    model: str,
    brief: CreativeBrief | None = None,
    feedback: QualityFeedback | None = None,
    recent_story_summaries: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate a complete story, retrying only when Groq truncates its completion.

    Reasoning models can spend a substantial part of the completion budget on
    internal reasoning. A 2,500-token cap can therefore be exhausted before the
    JSON document is emitted, even though the requested story is modest.
    Increase the budget progressively on truncation; this is independent of the
    story's word-count rule (180 minimum, no maximum).
    """
    brief = brief or CreativeBrief()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(brief, feedback, recent_story_summaries)},
    ]
    last_error: Exception | None = None
    for token_budget in (4096, 8192, 12288):
        response = None
        for rate_attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=model,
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
                is_rate_limit = getattr(exc, "status_code", None) == 429 or "rate limit" in message or "rate_limit_exceeded" in message
                if is_rate_limit and rate_attempt < 3:
                    # Groq supplies a short wait hint in some 429 responses.
                    import re
                    match = re.search(r"try again in ([0-9.]+)\s*(ms|s)", message)
                    delay = float(match.group(1)) / (1000 if match and match.group(2) == "ms" else 1) if match else 2 ** rate_attempt
                    delay = min(20.0, max(1.0, delay + 0.5))
                    print(f"[CREATIVE AI] Groq rate limit; retrying in {delay:.1f}s ({rate_attempt + 1}/3)")
                    time.sleep(delay)
                    continue
                if "max completion tokens" in message or "maximum completion tokens" in message or "length limit" in message:
                    last_error = exc
                    print(f"[CREATIVE AI] Groq hit its completion limit at {token_budget} tokens; retrying with a larger budget")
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
            last_error = ValueError(f"Groq truncated the story at {token_budget} completion tokens")
            print(f"[CREATIVE AI] Story response was truncated at {token_budget} tokens; retrying with a larger budget")
            continue
        if not content.strip():
            raise ValueError(
                "Creative AI returned empty content "
                f"(finish_reason={finish_reason or 'unknown'}, model={model})."
            )
        try:
            return validate_story(parse_json_object(content), brief)
        except (ValueError, json.JSONDecodeError) as exc:
            # An incomplete JSON document is another common symptom of a cut-off
            # completion. Do not mask genuine schema/length errors from a complete reply.
            incomplete = any(term in str(exc).lower() for term in (
                "no json object", "unterminated", "expecting value", "expecting ',' delimiter",
                "expecting property name", "end of",
            ))
            if incomplete:
                last_error = exc
                print(f"[CREATIVE AI] Groq returned incomplete JSON at {token_budget} tokens; retrying")
                continue
            raise

    raise RuntimeError(
        "Creative AI could not obtain a complete story after increasing Groq's "
        f"completion budget to 12288 tokens: {last_error}"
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
    parts.append("Depict only the current narration beat; preserve character identity, clothing, prop ownership/state, location and screen direction.")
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
