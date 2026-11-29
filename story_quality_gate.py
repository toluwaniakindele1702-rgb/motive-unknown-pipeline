#!/usr/bin/env python3
"""Pre-production Story Quality AI gate: review, coach, rewrite; never block production."""
from __future__ import annotations
import json, re
from typing import Any

STORY_REVIEW_PROMPT = """You are the head comedy script editor for Relic Loop. Review a dialogue-driven animated comedy sketch, not a narrated prose story. Be strict; do not reward a script merely for having an absurd premise.

Evaluate: hook strength (first spoken line itself is funny and instantly intriguing), laugh density (fresh comic beat every one or two turns), dialogue naturalness (lines sound speakable), character distinction (speakers have different comic logic and voices), two-sided wit (both main characters create jokes), escalation (at least three connected comic turns), coherence (each line follows logically), originality, visual playability (actions/shots are filmable and speaker focus is clear), callback, final punchline, pacing and rewatchability.

A strong script starts in the middle of an absurd interaction with no greeting, biography or explanatory paragraph. Every line must land a joke, reveal character, create a funny image, sharpen conflict, deliver a comeback, heighten the premise or set up a payoff. Reject long speeches, generic banter, repetitive question-answer exchanges, passive supporting characters, repeated versions of the same joke, random accidents, narrator explanations, weak hooks and stories where the ending is the only funny part. The premise must be absurd but the dialogue logic must remain coherent. Both main speakers must actively contribute. The last line should be a strong reversal, callback or button.

Review the supplied structured dialogue, character descriptions and hook. Keep all spoken exchanges in direct dialogue form. Do not recommend turning the dialogue into a prose paragraph. Return JSON only: {"scores":{"opening_hook":number,"laugh_density":number,"dialogue_naturalness":number,"character_distinction":number,"two_sided_wit":number,"escalation":number,"coherence":number,"originality":number,"visual_playability":number,"callback":number,"payoff":number,"pacing":number},"overall_score":number,"issues":["..."],"rewrite_brief":"...","verdict":"revise|ready"}.
If opening_hook, laugh_density, dialogue_naturalness, character_distinction, two_sided_wit, escalation, coherence, visual_playability, payoff or pacing is below 7, verdict revise. A weak first line or passive second character requires revise regardless of average. Review is advisory only; production must proceed after bounded rewrite attempts."""
DIMENSIONS=("opening_hook","laugh_density","dialogue_naturalness","character_distinction","two_sided_wit","escalation","coherence","originality","visual_playability","callback","payoff","pacing")

def _parse(raw: str)->dict:
    raw=(raw or "").strip()
    raw=re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$","",raw,flags=re.I)
    a,b=raw.find("{"),raw.rfind("}")
    if a<0 or b<a: raise ValueError("Story Quality AI returned no JSON")
    value=json.loads(raw[a:b+1])
    if not isinstance(value,dict): raise ValueError("Review response must be an object")
    return value

def review_story(client:Any, model:str, story:dict)->dict:
    response=client.chat.completions.create(model=model,messages=[
        {"role":"system","content":STORY_REVIEW_PROMPT},
        {"role":"user","content":"Review this structured dialogue comedy sketch.\n"+json.dumps({"title":story.get("title"),"characters":story.get("characters"),"dialogue":story.get("dialogue"),"hook_type":story.get("hook_type")},ensure_ascii=False)}
    ],temperature=0.15,max_completion_tokens=1500)
    data=_parse(response.choices[0].message.content or "")
    scores=data.get("scores") if isinstance(data.get("scores"),dict) else {}
    normalized={}
    for dim in DIMENSIONS:
        try: n=float(scores.get(dim))
        except (TypeError,ValueError): n=None
        normalized[dim]=round(n,1) if n is not None and 1<=n<=10 else None
    valid=[v for v in normalized.values() if v is not None]
    overall=data.get("overall_score")
    try: overall=float(overall)
    except (TypeError,ValueError): overall=sum(valid)/len(valid) if valid else None
    issues=data.get("issues",[])
    if isinstance(issues,str): issues=[issues]
    issues=[str(x).strip() for x in issues if str(x).strip()][:8] if isinstance(issues,list) else []
    brief=str(data.get("rewrite_brief","")).strip()
    critical=[normalized[k] for k in ("opening_hook","laugh_density","dialogue_naturalness","character_distinction","two_sided_wit","escalation","coherence","visual_playability","payoff","pacing")]
    verdict="revise" if any(x is None or x<7 for x in critical) or data.get("verdict")=="revise" else "ready"
    return {"scores":normalized,"overall_score":round(overall,1) if overall is not None else None,"issues":issues,"rewrite_brief":brief,"verdict":verdict}

def coach_feedback(review:dict)->dict:
    scores=review.get("scores",{})
    low=[f"{k.replace('_',' ')} scored {v}/10; improve this deliberately." for k,v in scores.items() if v is not None and v<8]
    return {"overall_score":review.get("overall_score"),"strengths":[],"improvements":review.get("issues",[])+low,
      "continuity_notes":[],"pacing_notes":[review.get("rewrite_brief","")],"story_notes":["Story Quality AI notes: "+review.get("rewrite_brief","")]}

def run_story_gate(client:Any, model:str, generate, feedback, max_rewrites:int=2,
                   candidate_count:int=2)->tuple[dict,list[dict],dict]:
    """Generate, compare, coach and retain the strongest successfully generated sketch.

    A failed candidate or rewrite is recorded, not allowed to discard a valid
    candidate already produced. Quality review remains advisory and best-effort.
    """
    history=[]
    candidates=[]
    generation_errors=[]
    count=max(1,min(3,int(candidate_count)))
    for candidate_index in range(count):
        try:
            candidate=generate(feedback)
        except Exception as exc:
            message=type(exc).__name__+": "+str(exc)[:400]
            generation_errors.append(exc)
            history.append({"candidate":candidate_index+1,
                            "generation_error":message,
                            "candidate_skipped":True})
            continue
        try:
            review=review_story(client,model,candidate)
            history.append({"candidate":candidate_index+1,**review})
            score=review.get("overall_score")
            if score is None:
                values=[v for v in review.get("scores",{}).values() if v is not None]
                score=sum(values)/len(values) if values else 0.0
            candidates.append((float(score),candidate,review))
        except Exception as exc:
            history.append({"candidate":candidate_index+1,
                            "review_unavailable":type(exc).__name__+": "+str(exc)[:400],
                            "advisory_fallback":True})
            candidates.append((float("-inf"),candidate,None))

    if not candidates:
        detail="; ".join(str(error)[:300] for error in generation_errors[-3:])
        raise RuntimeError("Story Quality Gate could not obtain any valid story candidate. "+detail) from (generation_errors[-1] if generation_errors else None)

    # If every review is unavailable, preserve the first generated sketch and
    # continue production. Review availability is never a production gate.
    scored=[item for item in candidates if item[2] is not None]
    if not scored:
        return candidates[0][1],history,feedback

    best_score,best_story,best_review=max(scored,key=lambda item:item[0])
    coaching_review=best_review
    for attempt in range(max(0,int(max_rewrites))):
        if coaching_review["verdict"]=="ready":
            break
        feedback=coach_feedback(coaching_review)
        try:
            candidate=generate(feedback)
        except Exception as exc:
            history.append({"rewrite_attempt":attempt+1,
                            "generation_error":type(exc).__name__+": "+str(exc)[:400],
                            "best_candidate_retained":True})
            break
        try:
            candidate_review=review_story(client,model,candidate)
            history.append({"rewrite_attempt":attempt+1,**candidate_review})
            score=candidate_review.get("overall_score")
            if score is None:
                values=[v for v in candidate_review.get("scores",{}).values() if v is not None]
                score=sum(values)/len(values) if values else 0.0
            if float(score) > best_score:
                best_score,best_story,best_review=float(score),candidate,candidate_review
            coaching_review=candidate_review
        except Exception as exc:
            history.append({"rewrite_attempt":attempt+1,
                            "review_unavailable":type(exc).__name__+": "+str(exc)[:400],
                            "advisory_fallback":True})
            break
    return best_story,history,feedback

def self_test():
    sample={"scores":{"opening_hook":5,"clarity":8,"escalation":6,"originality":6,"character_voice":8,"pacing":5,"payoff":6,"rewatchability":6},"issues":["Weak hook"],"rewrite_brief":"Start with the problem.","verdict":"revise"}
    parsed=_parse(json.dumps(sample))
    assert parsed["verdict"]=="revise"
    assert coach_feedback({"scores":sample["scores"],"issues":["Weak hook"],"rewrite_brief":"Fix hook"})["pacing_notes"]
    print("Story Quality AI tests passed")
if __name__=="__main__": self_test()
