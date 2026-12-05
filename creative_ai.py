#!/usr/bin/env python3
"""Creative AI component for Relic Loop.\n\nResponse handling includes schema-aware retries for malformed LLM output.

Generates original, filmable stickman-comedy stories and incorporates Quality AI
feedback as advisory context. Quality feedback never acts as a production gate.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass
class CreativeBrief:
    topic: str = ""
    hook_style: str = ""
    duration_seconds: tuple[int, int] = (50, 90)
    target_words: tuple[int, int] = (180, 215)
    protagonist: str = "two distinctive stylized cartoon characters with expressive faces and full-body acting"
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


SYSTEM_PROMPT = """You are the lead comedy showrunner and story editor for Chispa-Pifia. Create
fresh, laugh-dense, highly filmable animated comedy Shorts with original premises.

CORE COMEDY IDENTITY:
- Write grounded, absurdist situational comedy about recognisable everyday life:
  work, school, family, roommates, shopping, restaurants, public transport,
  customer service, social embarrassment, small competitions, misunderstandings,
  overconfidence, petty rivalries and ridiculous attempts to look competent.
- The humour comes from character behaviour, sharp dialogue, visual mishaps,
  escalating consequences, awkward reactions and clever callbacks.
- Do NOT use science fiction, fantasy quests, superheroes, magic, time travel,
  time machines, time loops, portals, alternate timelines, aliens, talking
  appliances, or cosmic/multiverse premises. No futuristic gimmicks.
- Never default to a coffee shop, laboratory, invention, machine malfunction,
  or the same two-character setup. Choose a specific fresh everyday setting.
- Do not recycle a previous story's central situation, joke sequence, character
  dynamic, prop gimmick, title pattern or ending. A new title on an old plot is
  still a duplicate.

Write one complete story with an immediate, filmable opening action, a clear
protagonist goal, a distinctive comic flaw, at least four connected cause-and-effect
escalations, frequent joke beats, a meaningful midpoint reversal, and a specific
final payoff that rewards an early setup.

HOOK DESIGN:
- Use the assigned hook style in the first sentence; begin inside an unusual
  situation, not with background or "Once upon a time".
- Create one clear curiosity gap in the first 1-3 seconds and make its answer
  genuinely matter to the story.
- Plant a concrete detail early that can pay off in the ending.
- Add a genuine mid-story rehook around the middle: a new discovery, reversal,
  complication or unexpected consequence. Do not merely say "but things got worse".
- Escalate the same central situation at least three times. Each turn must be
  caused by the previous one; no disconnected events or random twists.
- Resolve the central question. Do not withhold the answer just to manufacture
  suspense.

VOICEOVER WRITING:
- Write for a human listener, not a reader: varied sentence lengths, natural
  contractions, crisp spoken phrasing and occasional short dialogue.
- Use punctuation to create natural pauses before important reveals.
- Avoid long exposition, repeated information, generic AI phrases, moralizing,
  filler and sentences that are difficult to say aloud.
- Every sentence must advance the action, character, emotion or curiosity.

The story must be safe, non-graphic and suitable for a broad audience. Do not
include dangerous stunts, sexual content, or instructions for risky behaviour.

Use prior Quality AI feedback as useful creative guidance, not as a rigid
checklist. Preserve elements that worked; improve recurring weaknesses where
they fit the new story. A low score is not a reason to refuse, abort or return
no story. Never decide whether a production run should be cancelled or uploaded.

Return ONLY valid JSON with exactly these keys:
{"title":"...","narration":"...","protagonist":"...","supporting_characters":["..."],"setting":"...","characters":[{"name":"...","gender":"male|female","role":"...","voice_style":"...","visual_description":"distinctive hair, clothing and visual traits"}],"script":[{"type":"narration|dialogue","speaker":"Narrator or exact character name","text":"one spoken line"}]}
CAST AND PERFORMANCE RULES:
- Declare every speaking character exactly once in characters, including gender, a short distinct voice_style (for example calm/deep, bright/quick, dry/deadpan), and a visually distinctive appearance (hair/headwear, outfit and one memorable feature). Use only male or female for TTS voice selection.
- The narrator is separate from the cast and is used only for genuine narration, not to read character dialogue.
- Write the entire spoken story in script order. Use 10-14 distinct, short, natural dialogue turns shared between the two named characters; keep the complete script to no more than 18 spoken segments so each turn can receive its own shot. Alternate speakers where story logic supports it. Avoid a single long narrator monologue. Keep each turn short enough to animate as its own speaking shot.
- Every dialogue script segment must name a character present in characters. Narration segments must use speaker Narrator.
- narration must equal all script text joined in order, so word count and captions remain auditable. No line may be omitted or repeated.
No markdown, scene list, image prompts or extra keys."""


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’\-]+\b", text or ""))


def parse_json_object(raw: str) -> dict[str, Any]:
    """Extract JSON from plain, fenced, or prose-wrapped model output."""
    if isinstance(raw, list):
        raw = "".join(str(part.get("text", "")) if isinstance(part, Mapping) else str(part) for part in raw)
    text = str(raw or "").strip().lstrip("\ufeff")
    if not text:
        raise ValueError("Creative AI returned an empty response")
    unfenced = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I).strip()
    start = unfenced.find("{")
    if start >= 0:
        try:
            value, _ = json.JSONDecoder().raw_decode(unfenced[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    for candidate in (text, unfenced):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Creative AI response did not contain a valid JSON object")


def validate_story(value: Mapping[str, Any], brief: CreativeBrief | None = None) -> dict[str, Any]:
    brief = brief or CreativeBrief()
    story = {
        "title": str(value.get("title", "")).strip()[:90],
        "narration": " ".join(str(value.get("narration", "")).split()),
        "protagonist": str(value.get("protagonist", "")).strip() or "The stickman",
        "supporting_characters": value.get("supporting_characters", []),
        "setting": str(value.get("setting", "")).strip() or "Everyday location",
        "characters": value.get("characters", []),
        "script": value.get("script", []),
    }
    if not story["title"]:
        raise ValueError("Creative AI story is missing a title")
    forbidden_premises = (
        "time travel", "time-travel", "time machine", "time-machine",
        "time loop", "time-loop", "chronocup", "alternate timeline",
        "portal to the past", "travel through time",
    )
    combined_premise = (story["title"] + " " + story["narration"]).casefold()
    matched = next((term for term in forbidden_premises if term in combined_premise), None)
    if matched:
        raise ValueError(f"Forbidden recycled/sci-fi premise detected: {matched}")
    count = word_count(story["narration"])
    low, high = brief.target_words
    if not low <= count <= high:
        raise ValueError(f"Story has {count} words; expected {low}-{high}")
    supporting = story["supporting_characters"]
    if not isinstance(supporting, list):
        supporting = []
    story["supporting_characters"] = [str(x).strip() for x in supporting if str(x).strip()][:2]
    characters = story["characters"] if isinstance(story["characters"], list) else []
    clean_cast = []
    for item in characters[:3]:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name", "")).strip()
        gender = str(item.get("gender", "")).strip().lower()
        visual_description = str(item.get("visual_description", "")).strip()
        if name and gender in {"male", "female"}:
            if not visual_description:
                raise ValueError(f"Character {name!r} is missing a visual_description for consistent image generation")
            clean_cast.append({"name": name, "gender": gender,
                               "role": str(item.get("role", "")).strip()[:120],
                               "voice_style": str(item.get("voice_style", "")).strip()[:100],
                               "visual_description": visual_description[:180]})
    script = story["script"] if isinstance(story["script"], list) else []
    clean_script = []
    for item in script[:80]:
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("type", "")).strip().lower()
        speaker = str(item.get("speaker", "")).strip()
        text = " ".join(str(item.get("text", "")).split())
        if kind in {"narration", "dialogue"} and speaker and text:
            if kind == "narration":
                speaker = "Narrator"
            elif speaker not in {c["name"] for c in clean_cast}:
                raise ValueError(f"Dialogue speaker {speaker!r} is missing from the declared cast")
            clean_script.append({"type": kind, "speaker": speaker, "text": text})
    if len(clean_cast) < 2:
        raise ValueError("The story must declare at least two named characters with gender for distinct dialogue voices")
    if len({x["speaker"] for x in clean_script if x["type"] == "dialogue"}) < 2:
        raise ValueError("The structured script must contain dialogue from at least two declared characters")
    if len(clean_script) > 18:
        raise ValueError("The structured script must contain no more than 18 spoken turns for speaker-specific shots")
    if clean_script:
        combined = " ".join(x["text"] for x in clean_script)
        if re.sub(r"\s+", " ", combined).strip() != story["narration"]:
            raise ValueError("Structured script text must exactly match narration in spoken order")
        if not clean_cast and any(x["type"] == "dialogue" for x in clean_script):
            raise ValueError("Dialogue requires a declared character cast with gender")
    story["characters"] = clean_cast
    story["script"] = clean_script
    return story


def build_user_prompt(
    brief: CreativeBrief,
    feedback: QualityFeedback | None = None,
    recent_story_summaries: Sequence[str] = (),
) -> str:
    low_seconds, high_seconds = brief.duration_seconds
    low_words, high_words = brief.target_words
    topic = brief.topic.strip() or "Invent a completely fresh grounded everyday absurdist comedy premise from a setting and conflict not used in the recent-story history."
    recent = [str(x).strip() for x in recent_story_summaries if str(x).strip()][:10]
    recent_text = "\n".join("- " + x for x in recent) if recent else "No recent-story history supplied."
    return f"""Create one original Chispa-Pifia story.

Topic or seed: {topic}
Voiceover duration: {low_seconds}-{high_seconds} seconds.
Narration length: {low_words}-{high_words} words.
Protagonist: {brief.protagonist}
Visual identity to preserve: {brief.visual_style}

Quality AI feedback from previous completed videos (advisory, not a pass/fail gate):
{(feedback or QualityFeedback()).as_prompt_context()}

Avoid repeating these recent premises:
{recent_text}

Make the premise distinct from recent examples. Keep the first line under 12 words where possible, start on an active problem or outrageous claim, and make the opening understandable without context. Every 1-2 sentences must land a clear joke, comic reaction, escalation or witty dialogue. Build laughs throughout, not only at the ending. Avoid exposition-only stretches. Use dialogue with distinct character attitudes, not interchangeable generic lines. Assigned hook style: {brief.hook_style or "choose the strongest of curiosity, in-medias-res, mystery, emotional or unexpected-reveal"}. The first sentence must be a concrete visual action or surprising fact, not an introduction. Establish an unanswered story question immediately, add a meaningful mid-story rehook, then deliver an earned payoff. Use connected escalation and natural spoken phrasing; write scenes, not a synopsis."""


def generate_story(
    client: Any,
    model: str,
    brief: CreativeBrief | None = None,
    feedback: QualityFeedback | None = None,
    recent_story_summaries: Sequence[str] = (),
) -> dict[str, Any]:
    """Call an OpenAI-compatible Groq client and return a validated story."""
    brief = brief or CreativeBrief()
    base_prompt = build_user_prompt(brief, feedback, recent_story_summaries)
    correction = ""
    last_error: Exception | None = None
    for attempt in range(1, 4):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": base_prompt + correction},
            ],
            temperature=max(0.35, 0.85 - 0.15 * (attempt - 1)),
            max_completion_tokens=3000,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""
        try:
            return validate_story(parse_json_object(content), brief)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            last_error = exc
            correction = (
                "\n\nSCHEMA CORRECTION (attempt " + str(attempt + 1) + " of 3): "
                "Your previous response was invalid: " + str(exc)[:500] + ". "
                "Return a complete corrected JSON object only. No markdown or commentary. "
                "Ensure narration exactly matches script text and every character has visual_description."
            )
    raise ValueError(f"Creative AI failed schema validation after 3 attempts: {last_error}")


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
    render_character_reference_image as generate_character_reference_image,
)


def create_visual_brief(
    scene_number: int,
    narration_beat: str,
    protagonist_identity: str,
    setting: str,
    previous_scene_state: str = "",
    shot_direction: str = "medium vertical 9:16 action shot, strong readable silhouette",
    important_props: Sequence[str] = (),
    character_identities: Sequence[str] = (),
    visible_characters: Sequence[str] = (),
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
        character_identities=tuple(character_identities),
        visible_characters=tuple(visible_characters),
    )
