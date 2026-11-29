#!/usr/bin/env python3
"""Evidence-based story review and comedy punch-up; advisory, never blocks production."""
from __future__ import annotations
import json, re, time
from typing import Any

DIMENSIONS=("opening_hook","laugh_density","dialogue_naturalness","character_distinction",
            "two_sided_wit","escalation","coherence","originality","visual_playability",
            "callback","payoff","pacing")
CRITICAL=("opening_hook","laugh_density","dialogue_naturalness","two_sided_wit",
          "escalation","coherence","callback","payoff","pacing")

STORY_REVIEW_PROMPT = """You are the senior comedy script editor and punch-up writer for Relic Loop. Review a dialogue-driven animated comedy sketch. Both main speakers must be funny and active. Judge the actual spoken lines, not the novelty of the premise. Be exacting and evidence-based. A merely weird idea is not automatically funny.

Review the complete 14–24-turn dialogue sketch against these standards:
1. OPENING HOOK: The FIRST spoken line itself must be instantly funny, specific and curiosity-provoking. It should drop us into a problem already happening. A merely odd statement or explanation scores at most 6.
2. LAUGH DENSITY: Every one or two turns should create a fresh laugh through a joke, comeback, absurd image, reversal or escalation. Count lines that are only explanation as dead air.
3. NATURALNESS: Lines must sound like spontaneous spoken banter, with contractions and varied rhythm. Penalize theatrical monologues, exposition, overlong lists, repeated question-answer scaffolding and phrases no person would naturally say.
4. TWO-SIDED WIT: Both speakers must independently create jokes, challenge each other and change the direction of the scene. Do not reward one character acting as an interviewer.
5. ESCALATION: At least three connected beats must change the stakes, create consequences or force a new strategy. Rewording the same gag is NOT escalation.
6. CALLBACK: A concrete word, object, rule or claim planted early must return near the end in a changed, more surprising context. A passing mention is not a callback.
7. PAYOFF: The final two turns must set up and deliver a strong reversal, status flip or consequence. The final line must transform an earlier detail; a summary, mild pun or generic tag scores at most 6.
8. COHERENCE: Each line must logically respond to the previous one while adding a new comic move.
9. PACING: Cut filler, redundant explanations and any stretch without a laugh or meaningful story change.
10. VISUAL PLAYABILITY: Actions should be specific and filmable; dialogue coverage must show the current speaker.

For every issue, cite the exact dialogue turn number(s) and explain what is weak. Do not invent a criticism that is not visible in the submitted script. Do not inflate scores because the premise sounds creative. Score each dimension 1–10; 8 means genuinely strong, 9 means exceptional, 10 is rare. If a critical dimension is below 8, verdict MUST be revise.

Return JSON only:
{"scores":{"opening_hook":number,"laugh_density":number,"dialogue_naturalness":number,"character_distinction":number,"two_sided_wit":number,"escalation":number,"coherence":number,"originality":number,"visual_playability":number,"callback":number,"payoff":number,"pacing":number},"overall_score":number,"issues":["Turn 1: ..."],"rewrite_brief":"Specific actionable rewrite instructions, naming the weak turns and the exact improvement needed.","verdict":"revise|ready"}.
Review remains advisory only. It must never block rendering or publishing after bounded attempts."""

def _parse(raw: str)->dict:
    raw=(raw or "").strip()
    raw=re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$","",raw,flags=re.I)
    a,b=raw.find("{"),raw.rfind("}")
    if a<0 or b<a: raise ValueError("Story Quality AI returned no JSON")
    value=json.loads(raw[a:b+1])
    if not isinstance(value,dict): raise ValueError("Review response must be an object")
    return value

def review_story(client:Any, model:str, story:dict)->dict:
    """Review with one bounded retry for malformed/truncated provider responses."""
    payload={"title":story.get("title"),"characters":story.get("characters"),
             "dialogue":story.get("dialogue"),"hook_type":story.get("hook_type")}
    last_error=None
    for attempt in range(2):
        try:
            response=client.chat.completions.create(model=model,messages=[
                {"role":"system","content":STORY_REVIEW_PROMPT},
                {"role":"user","content":"Review this exact sketch. Cite turn numbers for weaknesses.\n"+json.dumps(payload,ensure_ascii=False)}
            ],temperature=0.1,max_completion_tokens=2400)
            data=_parse(response.choices[0].message.content or "")
            scores=data.get("scores") if isinstance(data.get("scores"),dict) else {}
            normalized={}
            for dim in DIMENSIONS:
                try: n=float(scores.get(dim))
                except (TypeError,ValueError): n=None
                normalized[dim]=round(n,1) if n is not None and 1<=n<=10 else None
            missing=[key for key,value in normalized.items() if value is None]
            if missing:
                raise ValueError("Quality review omitted valid scores for: "+", ".join(missing))
            issues=data.get("issues",[])
            if isinstance(issues,str): issues=[issues]
            issues=[str(x).strip() for x in issues if str(x).strip()][:10] if isinstance(issues,list) else []
            brief=str(data.get("rewrite_brief","")).strip()
            # Compute the score from dimension scores; do not trust a flattering
            # aggregate that contradicts weak hook/callback/payoff dimensions.
            weights={"opening_hook":1.5,"laugh_density":1.4,"dialogue_naturalness":1.2,
                     "character_distinction":0.7,"two_sided_wit":1.1,"escalation":1.2,
                     "coherence":0.7,"originality":0.5,"visual_playability":0.5,
                     "callback":1.1,"payoff":1.4,"pacing":0.7}
            overall=sum(normalized[k]*weights[k] for k in DIMENSIONS)/sum(weights.values())
            verdict="revise" if any(normalized[k]<8 for k in CRITICAL) else "ready"
            return {"scores":normalized,"overall_score":round(overall,2),
                    "issues":issues,"rewrite_brief":brief,"verdict":verdict}
        except Exception as exc:
            last_error=exc
            if attempt==0:
                time.sleep(1)
    raise RuntimeError(f"Story Quality AI review failed after 2 attempts: {type(last_error).__name__}: {last_error}") from last_error

def coach_feedback(review:dict)->dict:
    scores=review.get("scores",{})
    low=[f"{k.replace('_',' ')} scored {v}/10; rewrite the specific weak turns until this reaches at least 8/10."
         for k,v in scores.items() if v is not None and v<8]
    brief=str(review.get("rewrite_brief","")).strip()
    targeted=("COMEDY PUNCH-UP REQUIREMENTS: "+brief+" "
              "Do not merely rephrase the existing script. Replace weak lines with sharper jokes. "
              "Make the first line independently funny; make every one or two turns land a fresh laugh; "
              "make both characters trade witty attacks and comebacks; escalate by changing stakes; "
              "plant a concrete detail early and transform it in the final third; end on a strong reversal.")
    return {"overall_score":review.get("overall_score"),"strengths":[],
            "improvements":review.get("issues",[])+low,
            "continuity_notes":[],"pacing_notes":[targeted],
            "story_notes":[targeted]}

def run_story_gate(client:Any, model:str, generate, feedback, max_rewrites:int=3,
                   candidate_count:int=2)->tuple[dict,list[dict],dict]:
    """Generate alternatives, review, and iteratively punch up the best candidate.

    Every rewrite is based on the best-known draft and its weakest dimensions,
    never on a lower-scoring intermediate rewrite. Reviews are advisory only.
    """
    history=[]; candidates=[]; generation_errors=[]
    count=max(1,min(3,int(candidate_count)))
    for candidate_index in range(count):
        try:
            candidate=generate(feedback)
        except Exception as exc:
            generation_errors.append(exc)
            history.append({"candidate":candidate_index+1,
                            "generation_error":type(exc).__name__+": "+str(exc)[:400],
                            "candidate_skipped":True})
            continue
        try:
            review=review_story(client,model,candidate)
            history.append({"candidate":candidate_index+1,**review})
            candidates.append((review["overall_score"],candidate,review))
        except Exception as exc:
            history.append({"candidate":candidate_index+1,
                            "review_unavailable":type(exc).__name__+": "+str(exc)[:400],
                            "advisory_fallback":True})
            candidates.append((float("-inf"),candidate,None))
    if not candidates:
        detail="; ".join(str(error)[:300] for error in generation_errors[-3:])
        raise RuntimeError("Story Quality Gate could not obtain any valid story candidate. "+detail) from (generation_errors[-1] if generation_errors else None)

    reviewed=[item for item in candidates if item[2] is not None]
    if not reviewed:
        return candidates[0][1],history,feedback
    best_score,best_story,best_review=max(reviewed,key=lambda item:item[0])
    if best_review["verdict"]=="ready":
        return best_story,history,feedback

    for attempt in range(max(0,int(max_rewrites))):
        coaching=coach_feedback(best_review)
        try:
            rewritten=generate(coaching)
        except Exception as exc:
            history.append({"rewrite_attempt":attempt+1,
                            "generation_error":type(exc).__name__+": "+str(exc)[:400],
                            "best_candidate_retained":True})
            continue
        try:
            revised_review=review_story(client,model,rewritten)
            history.append({"rewrite_attempt":attempt+1,**revised_review})
            score=revised_review["overall_score"]
            if score>best_score:
                best_score,best_story,best_review=score,rewritten,revised_review
            # Continue coaching the best available draft, not the last draft.
            if best_review["verdict"]=="ready":
                break
        except Exception as exc:
            history.append({"rewrite_attempt":attempt+1,
                            "review_unavailable":type(exc).__name__+": "+str(exc)[:400],
                            "advisory_fallback":True,"best_candidate_retained":True})
            continue
    return best_story,history,feedback

def self_test():
    sample={"scores":{d:8 for d in DIMENSIONS},"overall_score":8,"issues":["Turn 1: weak hook"],"rewrite_brief":"Strengthen hook","verdict":"ready"}
    parsed=_parse(json.dumps(sample))
    assert parsed["verdict"]=="ready"
    assert coach_feedback({"scores":{"opening_hook":5},"issues":["Turn 1: Weak hook"],"rewrite_brief":"Open on the problem"})["pacing_notes"]
    print("Story Quality AI tests passed")
if __name__=="__main__": self_test()
