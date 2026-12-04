"""Re-run completion on still-unoccupied parts of the first pass's regions."""
from pathlib import Path
from tempfile import TemporaryDirectory

from make_filled_visualizer import parse_hit_objects
from webui_refinement import build_refinement_plan, merge_refinement_text


def residual_regions(notes, regions, threshold):
    spans = sorted((n["t"], n.get("end", n["t"])) for n in notes)
    gaps = []
    for left,right in regions:
        cursor = left
        for start,end in spans:
            if end < cursor:
                continue
            if start >= right:
                break
            if start - cursor > threshold:
                gaps.append([cursor,start])
            # Both a tap and the final millisecond of a hold are occupied.
            cursor = max(cursor,end+1)
            if cursor >= right:
                break
        if right-cursor > threshold:
            gaps.append([cursor,right])
    return gaps


def run_passes(params, run_once, publish, cancel, cancelled_error, original_notes):
    limit = params.get("extra_fill_passes",0)
    if not limit:
        return run_once(params,publish)
    original_keys = {(n["t"],n["c"]) for n in original_notes}
    carried = []
    index = 0
    def progress(update):
        update = dict(update,extra_fill_index=index,extra_fill_limit=limit)
        if update.get("phase") in ("finalizing","complete"):
            update["phase"] = "repeat_check"
        if carried and "preview_notes" in update:
            update["preview_notes"] = carried + (update["preview_notes"] or [])
        publish(update)

    result = run_once(params,progress)
    filled,regions = result[:2]
    if not filled or not regions:
        return result
    final = Path(filled)
    audio = params.get("resolved_audio_path") or params.get("audio_path") or (result[3] if len(result)>3 else None)
    with TemporaryDirectory(prefix="extra_fill_",dir=final.parent) as temp:
        for index in range(1,limit+1):
            if cancel.is_set():
                raise cancelled_error("追加补全已停止")
            notes = parse_hit_objects(final)
            remaining = residual_regions(notes, regions, params["gap_threshold"])
            if not remaining:
                break
            carried = [n for n in notes if (n["t"],n["c"]) not in original_keys]
            seed = (params["seed"]+index) % 2_000_000_000
            progress(dict(phase="preparing",holes=remaining,preview_notes=[],active_chunk=None))
            destination = Path(temp)/f"pass_{index}.osu"
            request = dict(params,beatmap_path=str(final),output_file=str(destination),holes=remaining,
                           audio_path=audio,resolved_audio_path=audio,seed=seed)
            candidate = run_once(request,progress)[0]
            if cancel.is_set():
                raise cancelled_error("追加补全已停止")
            if candidate:
                plan = build_refinement_plan(final,remaining,max(b for _,b in regions))
                if plan.editable:
                    raise ValueError("追加区间覆盖已有音符")
                text,_ = merge_refinement_text(plan,Path(candidate).read_text(encoding="utf-8-sig"))
                commit = Path(temp)/"merged.osu"
                commit.write_text(text,encoding="utf8",newline="")
                commit.replace(final)
    return result
